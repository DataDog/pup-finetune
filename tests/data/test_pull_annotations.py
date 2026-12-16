# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Pulling Datadog traces with --include-annotations and --annotation-queue."""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import ValidationError

from pup_finetune.data.dataset_dir import DatasetDir
from pup_finetune.data.pull import QUEUE_CACHE_FILE, PullOptions, _attach_annotations, collect, pull
from pup_finetune.data.schema import validate_row
from pup_finetune.data.split import SplitParams
from pup_finetune.datadog.annotations import (
    ANNOTATED_INTERACTIONS_BY_TRACE_PATH,
    ANNOTATION_QUEUES_PATH,
    TRACE_ID_BATCH_SIZE,
)
from pup_finetune.datadog.spans import EXPORT_PATH, SpanQuery
from pup_finetune.errors import SettingsConflict, StateError, UsageError
from tests.fakes.llmobs import FakeExportApi, page, span_item
from tests.fakes.pup import FakePup, PupCall

QUEUE_1 = "11111111-1111-4111-8111-111111111111"
QUEUE_2 = "22222222-2222-4222-8222-222222222222"

SYSTEM = {"role": "system", "content": "You are a synthetic helper."}
_TRACE_ID_TERM = re.compile(r"@trace_id:\(([^)]+)\)")


def _span(
    span_id: str,
    trace_id: str,
    question: str,
    answer: str,
    *,
    reasoning: str | None = None,
) -> dict[str, Any]:
    out_messages: list[dict[str, Any]] = []
    if reasoning is not None:
        out_messages.append({"role": "reasoning", "content": reasoning})
    out_messages.append({"role": "assistant", "content": answer})
    return span_item(
        span_id,
        trace_id,
        ml_app="synthetic-app",
        input={"messages": [SYSTEM, {"role": "user", "content": question}]},
        output={"messages": out_messages},
    )


def _install_annotations(
    fake: FakePup,
    *,
    by_trace: Mapping[str, list[dict[str, Any]]] | None = None,
    queues: Mapping[str, tuple[str, dict[str, str], list[dict[str, Any]]]] | None = None,
    export_handler: Any = None,
) -> FakePup:
    by_trace_map = dict(by_trace or {})
    queues_map = dict(queues or {})
    if export_handler is not None:
        fake.on("api", EXPORT_PATH, handler=export_handler)

    def api_router(call: PupCall) -> Any:
        parsed = urlsplit(call.args[1])
        path, qs = parsed.path, parse_qs(parsed.query)
        if path == ANNOTATION_QUEUES_PATH:
            data = []
            for qid in qs.get("queueIds", []):
                if qid in queues_map:
                    name, label_map, _ = queues_map[qid]
                    data.append(
                        {
                            "id": qid,
                            "type": "queues",
                            "attributes": {
                                "name": name,
                                "annotation_schema": {
                                    "label_schemas": [
                                        {"id": lid, "name": lname}
                                        for lid, lname in label_map.items()
                                    ]
                                },
                            },
                        }
                    )
            return {"data": data}
        if path == ANNOTATED_INTERACTIONS_BY_TRACE_PATH:
            items = [
                interaction
                for tid in qs.get("contentIds", [])
                for interaction in by_trace_map.get(tid, [])
            ]
            return {
                "data": {
                    "id": "by-trace",
                    "type": "annotated_interactions_by_trace",
                    "attributes": {"total_count": len(items), "annotated_interactions": items},
                }
            }
        if path.startswith(f"{ANNOTATION_QUEUES_PATH}/") and path.endswith(
            "/annotated-interactions"
        ):
            qid = path.split("/")[-2]
            _, _, items = queues_map.get(qid, ("", {}, []))
            return {
                "data": {
                    "id": qid,
                    "type": "annotated_interactions",
                    "attributes": {"annotated_interactions": items},
                }
            }
        raise AssertionError(f"unexpected api path: {call.args[1]}")

    fake.on("api", handler=api_router)
    return fake


def _queue_interaction(
    trace_id: str,
    ann_id: str,
    value: Any,
    *,
    label_id: str = "lbl-1",
    queue_id: str | None = QUEUE_1,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"int-{trace_id}",
        "type": "trace",
        "content_id": trace_id,
        "annotations": [
            {
                "id": ann_id,
                "label_values": [{"label_schema_id": label_id, "value": value}],
            }
        ],
    }
    if queue_id is not None:
        item["queue_id"] = queue_id
    return item


# --- PullOptions settings & validation ---------------------------------------------------


def test_pull_options_settings_stay_unchanged_without_annotations() -> None:
    base = PullOptions(SpanQuery(ml_app="app")).settings()
    assert "include_annotations" not in base
    assert "annotation_queue" not in base

    inc = PullOptions(SpanQuery(ml_app="app"), include_annotations=True).settings()
    assert inc["include_annotations"] is True
    assert "annotation_queue" not in inc

    queued = PullOptions(SpanQuery(), annotation_queue=QUEUE_1.upper())
    assert queued.include_annotations is True
    assert queued.annotation_queue == QUEUE_1
    assert queued.settings()["include_annotations"] is True
    assert queued.settings()["annotation_queue"] == QUEUE_1

    with pytest.raises(UsageError, match="not a valid UUID"):
        PullOptions(SpanQuery(), annotation_queue="not-a-uuid")


# --- include_annotations -----------------------------------------------------------------


def test_collect_with_include_annotations_attaches_annotations_by_trace() -> None:
    pages = [
        page(
            [
                _span("s1", "trace-1", "Question one?", "Answer one."),
                _span("s2", "trace-2", "Question two?", "Answer two."),
            ]
        )
    ]
    fake = FakeExportApi(pages).install(FakePup())
    _install_annotations(
        fake,
        by_trace={"trace-1": [_queue_interaction("trace-1", "ann-1", ["Good"])]},
        queues={QUEUE_1: ("Review Queue", {"lbl-1": "quality"}, [])},
    )
    collection = collect(
        fake.client(), PullOptions(SpanQuery(ml_app="synthetic-app"), include_annotations=True)
    )
    assert (collection.annotated_rows, collection.annotated_traces) == (1, 1)
    by_id = {row.id: row for row in collection.rows}
    assert by_id["trace-1:s1"].source.annotations == [
        {
            "id": "ann-1",
            "interaction_id": "int-trace-1",
            "queue_id": QUEUE_1,
            "queue_name": "Review Queue",
            "labels": {"quality": {"value": ["Good"]}},
        }
    ]
    assert by_id["trace-2:s2"].source.annotations == []


# --- annotation_queue --------------------------------------------------------------------


def test_collect_with_empty_annotation_queue_skips_span_export() -> None:
    export = FakeExportApi([])
    fake = export.install(FakePup())
    _install_annotations(fake, queues={QUEUE_1: ("Empty Queue", {}, [])})

    collection = collect(fake.client(), PullOptions(SpanQuery(), annotation_queue=QUEUE_1))
    assert collection.rows == []
    assert collection.stopped == "exhausted"
    assert collection.queue_annotations is not None
    assert collection.queue_annotations.queue_name == "Empty Queue"
    assert export.requests == []


def test_collect_with_annotation_queue_batches_over_50_traces_and_caches(tmp_path: Path) -> None:
    total = TRACE_ID_BATCH_SIZE + 5
    trace_ids = [f"trace-{i:03d}" for i in range(total)]
    spans_by_trace = {
        tid: _span(f"s-{tid}", tid, f"Unique question for {tid}?", f"Answer for {tid}.")
        for tid in trace_ids
    }
    queue_items = [
        _queue_interaction(tid, f"ann-{tid}", ["Pass"], queue_id=None) for tid in trace_ids
    ]
    export_queries: list[str] = []

    def export_handler(call: PupCall) -> dict[str, Any]:
        body = call.stdin_json()
        query_text = body["data"]["attributes"]["filter"]["query"]
        export_queries.append(query_text)
        match = _TRACE_ID_TERM.search(query_text)
        assert match is not None
        requested = [part.strip().strip('"') for part in match.group(1).split(" OR ")]
        return page([spans_by_trace[tid] for tid in requested if tid in spans_by_trace])

    fake = FakeExportApi([]).install(FakePup())
    _install_annotations(
        fake,
        queues={QUEUE_1: ("Big Queue", {"lbl-1": "verdict"}, queue_items)},
        export_handler=export_handler,
    )
    cache = tmp_path / "raw"
    options = PullOptions(
        SpanQuery(ml_app="synthetic-app", query="@status:ok"),
        annotation_queue=QUEUE_1,
        target_count=total,
    )
    first = collect(fake.client(), options, cache_dir=cache)
    assert len(export_queries) == 2
    assert '@ml_app:"synthetic-app"' in export_queries[0]
    assert "(@status:ok)" in export_queries[0]
    assert (len(first.rows), first.annotated_rows, first.annotated_traces) == (total, total, total)
    assert (first.export.pages_fetched, first.export.pages_cached) == (2, 0)
    entries = sorted(p.name for p in cache.iterdir())
    assert QUEUE_CACHE_FILE in entries
    batch_dirs = [name for name in entries if name.startswith("queue-batch-")]
    assert len(batch_dirs) == 2

    # Rerunning against the same cache replays both batches from disk without calling export or queue APIs.
    calls_before = len(fake.calls)
    second = collect(fake.client(), options, cache_dir=cache)
    assert len(export_queries) == 2
    assert (second.export.pages_fetched, second.export.pages_cached) == (0, 2)
    assert len(second.rows) == total
    # Only `auth status` was called to verify the cache account; no API calls.
    assert [c.args for c in fake.calls[calls_before:]] == [("auth", "status")] * 3


def test_collect_with_annotation_queue_respects_target_count_and_max_candidates() -> None:
    total = TRACE_ID_BATCH_SIZE + 5
    trace_ids = [f"trace-{i:03d}" for i in range(total)]
    spans_by_trace = {
        tid: _span(f"s-{tid}", tid, f"Unique prompt {tid}?", f"Reply {tid}.") for tid in trace_ids
    }
    queue_items = [
        _queue_interaction(tid, f"ann-{tid}", ["Pass"], queue_id=None) for tid in trace_ids
    ]
    export_calls = 0

    def export_handler(call: PupCall) -> dict[str, Any]:
        nonlocal export_calls
        export_calls += 1
        query_text = call.stdin_json()["data"]["attributes"]["filter"]["query"]
        match = _TRACE_ID_TERM.search(query_text)
        assert match is not None
        requested = [part.strip().strip('"') for part in match.group(1).split(" OR ")]
        return page([spans_by_trace[tid] for tid in requested])

    fake = FakeExportApi([]).install(FakePup())
    _install_annotations(
        fake,
        queues={QUEUE_1: ("Big Queue", {"lbl-1": "verdict"}, queue_items)},
        export_handler=export_handler,
    )
    # target_count stops after batch 1 without fetching batch 2.
    by_target = collect(
        fake.client(), PullOptions(SpanQuery(), annotation_queue=QUEUE_1, target_count=10)
    )
    assert export_calls == 1
    assert len(by_target.rows) == 10
    assert by_target.stopped == "target_count"

    # max_candidates stops at exact item count across batches.
    export_calls = 0
    by_cap = collect(
        fake.client(),
        PullOptions(SpanQuery(), annotation_queue=QUEUE_1, target_count=100, max_candidates=50),
    )
    assert export_calls == 1
    assert len(by_cap.rows) == 50
    assert by_cap.stopped == "max_candidates"


# --- rerun idempotency when annotations change in Datadog --------------------------------


@pytest.mark.parametrize("reasoning", ["omit", "preserve"])
def test_rerun_with_changed_annotations_in_datadog_never_conflicts(
    tmp_path: Path, reasoning: Any
) -> None:
    dataset = DatasetDir(tmp_path / "ds")
    base_span = _span("s1", "trace-1", "First question?", "First answer.")
    richer_span = _span(
        "s1", "trace-1", "First question?", "First answer.", reasoning="Think step by step."
    )

    def run_pull(span_obj: dict[str, Any], ann_value: str) -> Any:
        fake = FakeExportApi([page([span_obj])]).install(FakePup())
        _install_annotations(
            fake,
            by_trace={"trace-1": [_queue_interaction("trace-1", "ann-1", [ann_value])]},
            queues={QUEUE_1: ("Q", {"lbl-1": "grade"}, [])},
        )
        options = PullOptions(
            SpanQuery(ml_app="synthetic-app"),
            reasoning=reasoning,
            include_annotations=True,
        )
        return pull(fake.client(), options, dataset, SplitParams())

    _, first = run_pull(base_span, "Good")
    assert first.added == 1
    stored_annotations = dataset.rows()[0].source.annotations
    assert stored_annotations[0]["labels"]["grade"]["value"] == ["Good"]

    # Force a fresh span read + changed annotation in Datadog; stored source is kept cleanly.
    shutil.rmtree(dataset.raw_path)
    _, second = run_pull(richer_span, "Excellent")
    if reasoning == "omit":
        assert (second.added, second.unchanged, second.updated) == (0, 1, 0)
    else:
        assert (second.added, second.unchanged, second.updated) == (0, 0, 1)
        assert dataset.rows()[0].messages[-1].reasoning_content == "Think step by step."
    assert dataset.rows()[0].source.annotations == stored_annotations


def test_pull_rejects_changing_annotation_settings_on_rerun(tmp_path: Path) -> None:
    dataset = DatasetDir(tmp_path / "ds")
    fake = FakeExportApi([page([_span("s1", "trace-1", "Q?", "A.")])]).install(FakePup())
    _install_annotations(fake, queues={QUEUE_1: ("Q", {}, [])})

    pull(fake.client(), PullOptions(SpanQuery(ml_app="synthetic-app")), dataset, SplitParams())
    with pytest.raises(SettingsConflict):
        pull(
            fake.client(),
            PullOptions(SpanQuery(ml_app="synthetic-app"), include_annotations=True),
            dataset,
            SplitParams(),
        )
    with pytest.raises(SettingsConflict):
        pull(
            fake.client(),
            PullOptions(SpanQuery(ml_app="synthetic-app"), annotation_queue=QUEUE_1),
            dataset,
            SplitParams(),
        )


def test_queue_backed_rerun_succeeds_after_upstream_queue_membership_changes(
    tmp_path: Path,
) -> None:
    dataset = DatasetDir(tmp_path / "ds")
    spans_by_trace = {
        f"trace-{i}": _span(f"s-{i}", f"trace-{i}", f"Question {i}?", f"Answer {i}.")
        for i in range(1, 5)
    }
    current_items = [
        _queue_interaction("trace-1", "ann-1", ["Pass"], queue_id=None),
        _queue_interaction("trace-2", "ann-2", ["Pass"], queue_id=None),
    ]

    def make_client() -> Any:
        def export_handler(call: PupCall) -> dict[str, Any]:
            query_text = call.stdin_json()["data"]["attributes"]["filter"]["query"]
            match = _TRACE_ID_TERM.search(query_text)
            assert match is not None
            requested = [part.strip().strip('"') for part in match.group(1).split(" OR ")]
            return page([spans_by_trace[tid] for tid in requested if tid in spans_by_trace])

        fake = FakeExportApi([]).install(FakePup())
        _install_annotations(
            fake,
            queues={QUEUE_1: ("Live Queue", {"lbl-1": "verdict"}, list(current_items))},
            export_handler=export_handler,
        )
        return fake.client()

    options = PullOptions(SpanQuery(), annotation_queue=QUEUE_1, target_count=1)
    first_col, first_add = pull(make_client(), options, dataset, SplitParams())
    assert first_add.added == 1
    assert first_col.stopped == "target_count"

    # Upstream queue gains trace-3 and loses trace-1; rerun replays cached queue.json cleanly.
    current_items[:] = [
        _queue_interaction("trace-2", "ann-2", ["Pass"], queue_id=None),
        _queue_interaction("trace-3", "ann-3", ["Pass"], queue_id=None),
    ]
    second_col, second_add = pull(
        make_client(),
        PullOptions(SpanQuery(), annotation_queue=QUEUE_1, target_count=10),
        dataset,
        SplitParams(),
    )
    assert second_col.export.pages_cached == 1
    assert second_col.export.pages_fetched == 0
    assert second_add.added == 1
    assert {row.id for row in dataset.rows()} == {"trace-1:s-1", "trace-2:s-2"}

    # Even if queue.json alone is removed, hash-keyed batch dirs prevent SettingsConflict.
    (dataset.raw_path / QUEUE_CACHE_FILE).unlink()
    third_col, third_add = pull(
        make_client(),
        PullOptions(SpanQuery(), annotation_queue=QUEUE_1, target_count=10),
        dataset,
        SplitParams(),
    )
    assert third_col.export.pages_fetched == 1
    assert third_add.added == 1
    assert {row.id for row in dataset.rows()} == {"trace-1:s-1", "trace-2:s-2", "trace-3:s-3"}


def test_queue_cache_rejects_account_mismatch_and_corruption(tmp_path: Path) -> None:
    cache = tmp_path / "raw"
    export = FakeExportApi([page([_span("s1", "trace-1", "Q?", "A.")])])
    fake = export.install(FakePup())
    _install_annotations(
        fake,
        queues={
            QUEUE_1: (
                "Q",
                {"lbl-1": "grade"},
                [_queue_interaction("trace-1", "a1", "ok", queue_id=None)],
            )
        },
    )
    options = PullOptions(SpanQuery(), annotation_queue=QUEUE_1)
    collect(fake.client(), options, cache_dir=cache)

    export.account = {"site": "datadoghq.eu", "org": "other-org"}
    with pytest.raises(SettingsConflict, match="other-org"):
        collect(fake.client(), options, cache_dir=cache)

    export.account = {"site": "datadoghq.com", "org": "synthetic-org"}
    (cache / QUEUE_CACHE_FILE).write_text('{"queue_id": 123}\n', encoding="utf-8")
    with pytest.raises(StateError, match="invalid annotation queue cache"):
        collect(fake.client(), options, cache_dir=cache)


def test_pull_sanitizes_lone_surrogates_in_annotations_and_attach_validates(tmp_path: Path) -> None:
    dataset = DatasetDir(tmp_path / "ds")
    fake = FakeExportApi([page([_span("s1", "trace-1", "Q?", "A.")])]).install(FakePup())
    _install_annotations(
        fake,
        by_trace={
            "trace-1": [
                {
                    "id": "int-1",
                    "type": "trace",
                    "content_id": "trace-1",
                    "queue_id": QUEUE_1,
                    "queue_name": "Queue \ud800",
                    "annotations": [
                        {
                            "id": "ann-1",
                            "label_values": [
                                {
                                    "label_schema_id": "lbl-1",
                                    "name_when_saved": "note\ud800",
                                    "value": "bad \ud800 value",
                                    "reasoning": "reason \udfff",
                                }
                            ],
                        }
                    ],
                }
            ]
        },
        queues={QUEUE_1: ("Queue \ud800", {"lbl-1": "note\ud800"}, [])},
    )
    _, added = pull(
        fake.client(),
        PullOptions(SpanQuery(ml_app="synthetic-app"), include_annotations=True),
        dataset,
        SplitParams(),
    )
    assert added.added == 1
    stored = dataset.rows()[0]
    assert stored.source.annotations[0]["queue_name"] == "Queue \\ud800"
    assert stored.source.annotations[0]["labels"] == {
        "note\\ud800": {"value": "bad \\ud800 value", "reasoning": "reason \\udfff"}
    }

    # Direct callers passing unsanitized lone surrogates cannot bypass TrainingRow validation.
    row = validate_row(
        {
            "id": "r1",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
            "source": {"trace_id": "trace-1"},
        }
    )
    with pytest.raises(ValidationError, match="lone surrogate"):
        _attach_annotations([row], {"trace-1": [{"labels": {"note": {"value": "\ud800"}}}]})
