# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Unit tests for the Agent Observability Annotation API client."""

from __future__ import annotations

import json
import math
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from pup_finetune.datadog.annotations import (
    ANNOTATED_INTERACTIONS_BY_TRACE_PATH,
    ANNOTATION_QUEUES_PATH,
    QUEUE_ID_BATCH_SIZE,
    TRACE_ID_BATCH_SIZE,
    fetch_annotations_by_trace_ids,
    fetch_queue_annotations,
    fetch_queue_schemas,
    validate_queue_id,
)
from pup_finetune.errors import ExternalError, UsageError
from tests.fakes.pup import FakePup, PupCall, PupExit

QUEUE_1 = "11111111-1111-4111-8111-111111111111"
QUEUE_2 = "22222222-2222-4222-8222-222222222222"


def _queue_item(queue_id: str, name: str, labels: dict[str, str]) -> dict[str, Any]:
    return {
        "id": queue_id,
        "type": "queues",
        "attributes": {
            "name": name,
            "annotation_schema": {
                "label_schemas": [
                    {"id": lid, "name": lname, "type": "categorical"}
                    for lid, lname in labels.items()
                ]
            },
        },
    }


def _interaction(
    trace_id: str,
    annotations: list[dict[str, Any]],
    *,
    interaction_id: str = "int-1",
    kind: str = "trace",
    queue_id: str | None = QUEUE_1,
    queue_name: str | None = "evaluator label",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": interaction_id,
        "type": kind,
        "content_id": trace_id,
        "annotations": annotations,
    }
    if queue_id is not None:
        item["queue_id"] = queue_id
    if queue_name is not None:
        item["queue_name"] = queue_name
    return item


def _api_path(call: PupCall) -> tuple[str, dict[str, list[str]]]:
    assert call.args[0] == "api"
    parsed = urlsplit(call.args[1])
    return parsed.path, parse_qs(parsed.query)


# --- validate_queue_id -------------------------------------------------------------------


def test_validate_queue_id_normalizes_valid_uuids_and_rejects_bad_values() -> None:
    assert validate_queue_id(f"  {QUEUE_1.upper()}  ") == QUEUE_1
    for bad in (
        "",
        "   ",
        "not-a-uuid",
        QUEUE_1.replace("-", ""),
        f"../{QUEUE_1}",
        f"{{{QUEUE_1}}}",
    ):
        with pytest.raises(UsageError, match="not a valid UUID"):
            validate_queue_id(bad)


# --- fetch_queue_schemas -----------------------------------------------------------------


def test_fetch_queue_schemas_skips_empty_and_batches_over_50() -> None:
    fake = FakePup()
    assert fetch_queue_schemas(fake.client(), ["", "   "]) == {}
    assert fake.calls == []

    batches: list[list[str]] = []

    def handler(call: PupCall) -> dict[str, Any]:
        path, qs = _api_path(call)
        assert path == ANNOTATION_QUEUES_PATH
        ids = qs.get("queueIds", [])
        batches.append(ids)
        return {
            "data": [
                _queue_item(qid, f"queue-{qid}", {f"lbl-{qid}": f"name-{qid}"})
                for qid in ids
                if qid != "missing-q"
            ]
        }

    fake.on("api", handler=handler)
    requested = [f"q-{i:03d}" for i in range(QUEUE_ID_BATCH_SIZE + 5)] + ["q-000", "missing-q"]
    schemas = fetch_queue_schemas(fake.client(), requested)
    assert [len(b) for b in batches] == [QUEUE_ID_BATCH_SIZE, 6]
    assert schemas["q-000"] == ("queue-q-000", {"lbl-q-000": "name-q-000"})
    assert "missing-q" not in schemas


@pytest.mark.parametrize("payload", ["not-an-object", {"data": "not-a-list"}])
def test_fetch_queue_schemas_rejects_malformed_responses(payload: Any) -> None:
    fake = FakePup().on("api", json=payload)
    with pytest.raises(ExternalError, match="annotation queues"):
        fetch_queue_schemas(fake.client(), [QUEUE_1])


def test_fetch_queue_schemas_treats_null_data_as_empty() -> None:
    fake = FakePup().on("api", json={"data": None})
    assert fetch_queue_schemas(fake.client(), [QUEUE_1]) == {}


# --- fetch_annotations_by_trace_ids ------------------------------------------------------


def test_fetch_annotations_by_trace_ids_empty_makes_no_calls() -> None:
    fake = FakePup()
    assert fetch_annotations_by_trace_ids(fake.client(), ["", "  "]) == {}
    assert fake.calls == []


def test_fetch_annotations_by_trace_ids_batches_paginates_and_resolves_schemas() -> None:
    trace_requests: list[tuple[list[str], int, int]] = []
    queue_requests: list[list[str]] = []

    def handler(call: PupCall) -> dict[str, Any]:
        path, qs = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            qids = qs.get("queueIds", [])
            queue_requests.append(qids)
            return {
                "data": [_queue_item(QUEUE_1, "Sentiment Queue", {"9beur2xk": "sentiment_live"})]
            }
        assert path == ANNOTATED_INTERACTIONS_BY_TRACE_PATH
        content_ids = qs.get("contentIds", [])
        offset = int(qs["offset"][0])
        limit = int(qs["limit"][0])
        trace_requests.append((content_ids, offset, limit))
        # First chunk has 3 interactions across 2 pages (page_limit=2); second chunk has 1.
        if content_ids[0] == "t-000":
            items = [
                _interaction(
                    "t-000",
                    [
                        {
                            "id": "ann-1",
                            "interaction_id": "int-1",
                            "label_values": [
                                {
                                    "label_schema_id": "9beur2xk",
                                    "name_when_saved": "sentiment_old",
                                    "type": "categorical",
                                    "value": ["Positive"],
                                    "assessment": "pass",
                                    "reasoning": "Accurate answer.",
                                },
                                {
                                    "label_schema_id": "empty-lbl",
                                    "name_when_saved": "unused",
                                    "value": [],
                                },
                            ],
                            "created_by": "user-1",
                            "created_at": "2026-10-19T17:15:03Z",
                            "modified_at": "2026-10-19T17:16:00Z",
                        }
                    ],
                    queue_id=QUEUE_1,
                    queue_name="stale-name",
                ),
                # Non-trace interaction must be ignored.
                _interaction(
                    "t-001",
                    [{"id": "ann-session", "label_values": {"note": "skip"}}],
                    kind="session",
                    queue_id=QUEUE_1,
                ),
                # Queue 2 is not returned by annotation-queues -> falls back to name_when_saved / id.
                _interaction(
                    "t-002",
                    [
                        {
                            "id": "ann-2",
                            "label_values": [
                                {
                                    "label_schema_id": "fallback-id-1",
                                    "name_when_saved": "helpfulness",
                                    "value": 5,
                                },
                                {"label_schema_id": "fallback-id-2", "value": False},
                            ],
                        }
                    ],
                    interaction_id="int-2",
                    queue_id=QUEUE_2,
                    queue_name="Fallback Queue",
                ),
            ]
            page_items = items[offset : offset + limit]
            return {
                "data": {
                    "id": "batch-1",
                    "type": "annotated_interactions_by_trace",
                    "attributes": {"total_count": len(items), "annotated_interactions": page_items},
                }
            }
        return {
            "data": {
                "id": "batch-2",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": 1,
                    "annotated_interactions": [
                        _interaction(
                            content_ids[0],
                            [
                                {
                                    "id": "ann-3",
                                    "label_values": [
                                        {"label_schema_id": "9beur2xk", "value": ["Neutral"]}
                                    ],
                                }
                            ],
                            interaction_id="int-3",
                            kind="experiment_trace",
                            queue_id=QUEUE_1,
                        )
                    ],
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    ids = [f"t-{i:03d}" for i in range(TRACE_ID_BATCH_SIZE + 3)] + ["t-000"]
    result = fetch_annotations_by_trace_ids(fake.client(), ids, page_limit=2)

    assert [(len(c), off, lim) for c, off, lim in trace_requests] == [
        (TRACE_ID_BATCH_SIZE, 0, 2),
        (TRACE_ID_BATCH_SIZE, 2, 2),
        (3, 0, 2),
    ]
    assert queue_requests == [[QUEUE_1, QUEUE_2]]
    assert set(result) == {"t-000", "t-002", f"t-{TRACE_ID_BATCH_SIZE:03d}"}
    assert result["t-000"] == [
        {
            "id": "ann-1",
            "interaction_id": "int-1",
            "queue_id": QUEUE_1,
            "queue_name": "Sentiment Queue",
            "created_by": "user-1",
            "created_at": "2026-10-19T17:15:03Z",
            "modified_at": "2026-10-19T17:16:00Z",
            "labels": {
                "sentiment_live": {
                    "value": ["Positive"],
                    "type": "categorical",
                    "assessment": "pass",
                    "reasoning": "Accurate answer.",
                }
            },
        }
    ]
    assert result["t-002"] == [
        {
            "id": "ann-2",
            "interaction_id": "int-2",
            "queue_id": QUEUE_2,
            "queue_name": "Fallback Queue",
            "labels": {
                "helpfulness": {"value": 5},
                "fallback-id-2": {"value": False},
            },
        }
    ]


def test_fetch_annotations_stops_pagination_at_exact_total_count() -> None:
    calls = 0

    def handler(call: PupCall) -> dict[str, Any]:
        nonlocal calls
        path, _ = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return {"data": []}
        calls += 1
        return {
            "data": {
                "id": "p",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": 2,
                    "annotated_interactions": [
                        _interaction("t1", [{"id": "a1", "label_values": {"ok": True}}]),
                        _interaction("t2", [{"id": "a2", "label_values": {"ok": False}}]),
                    ],
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t1", "t2"], page_limit=2)
    assert calls == 1
    assert set(result) == {"t1", "t2"}


def test_fetch_annotations_paginates_when_total_count_is_zero_with_full_pages() -> None:
    offsets: list[int] = []
    pages = [
        [
            _interaction("t1", [{"id": "a1", "label_values": {"ok": True}}], interaction_id="i1"),
            _interaction("t2", [{"id": "a2", "label_values": {"ok": True}}], interaction_id="i2"),
        ],
        [
            _interaction("t3", [{"id": "a3", "label_values": {"ok": True}}], interaction_id="i3"),
        ],
    ]

    def handler(call: PupCall) -> dict[str, Any]:
        path, qs = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return {"data": []}
        offset = int(qs["offset"][0])
        offsets.append(offset)
        batch = pages[0] if offset == 0 else pages[1] if offset == 2 else []
        return {
            "data": {
                "id": "p",
                "type": "annotated_interactions_by_trace",
                "attributes": {"total_count": 0, "annotated_interactions": batch},
            }
        }

    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t1", "t2", "t3"], page_limit=2)
    assert offsets == [0, 2]
    assert set(result) == {"t1", "t2", "t3"}


def test_fetch_annotations_paginates_short_pages_until_total_count() -> None:
    offsets: list[int] = []
    all_items = [
        _interaction(
            f"t{i}", [{"id": f"a{i}", "label_values": {"ok": True}}], interaction_id=f"i{i}"
        )
        for i in range(3)
    ]

    def handler(call: PupCall) -> dict[str, Any]:
        path, qs = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return {"data": []}
        offset = int(qs["offset"][0])
        offsets.append(offset)
        # Server caps page size to 1 even though page_limit is 10.
        return {
            "data": {
                "id": "p",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": len(all_items),
                    "annotated_interactions": all_items[offset : offset + 1],
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t0", "t1", "t2"], page_limit=10)
    assert offsets == [0, 1, 2]
    assert set(result) == {"t0", "t1", "t2"}


@pytest.mark.parametrize("total_count", [None, 10])
def test_fetch_annotations_breaks_when_server_repeats_items(total_count: int | None) -> None:
    calls = 0

    def handler(call: PupCall) -> dict[str, Any]:
        nonlocal calls
        path, _ = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return {"data": []}
        calls += 1
        assert calls <= 3, "pagination did not terminate on repeated items"
        attrs: dict[str, Any] = {
            "annotated_interactions": [
                _interaction(
                    "t1", [{"id": "a1", "label_values": {"ok": True}}], interaction_id="i1"
                ),
                _interaction(
                    "t2", [{"id": "a2", "label_values": {"ok": False}}], interaction_id="i2"
                ),
            ]
        }
        if total_count is not None:
            attrs["total_count"] = total_count
        return {"data": {"id": "p", "type": "annotated_interactions_by_trace", "attributes": attrs}}

    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t1", "t2"], page_limit=2)
    assert calls == 2
    assert set(result) == {"t1", "t2"}


def test_fetch_annotations_tolerates_404_missing_queues_and_preserves_inline_names() -> None:
    queue_calls: list[list[str]] = []

    def handler(call: PupCall) -> Any:
        path, qs = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            qids = qs.get("queueIds", [])
            queue_calls.append(qids)
            if QUEUE_2 in qids:
                return PupExit(1, "Error: HTTP 404 Not Found: annotation queue not found")
            return {"data": [_queue_item(QUEUE_1, "Live Queue", {"l1": "live_label"})]}
        return {
            "data": {
                "id": "p",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": 2,
                    "annotated_interactions": [
                        _interaction(
                            "t1",
                            [
                                {
                                    "id": "a1",
                                    "label_values": [{"label_schema_id": "l1", "value": "ok"}],
                                }
                            ],
                            interaction_id="i1",
                            queue_id=QUEUE_1,
                            queue_name="Stale Queue",
                        ),
                        _interaction(
                            "t2",
                            [
                                {
                                    "id": "a2",
                                    "label_values": [
                                        {
                                            "label_schema_id": "l2",
                                            "name_when_saved": "saved_label",
                                            "value": "bad",
                                        }
                                    ],
                                }
                            ],
                            interaction_id="i2",
                            queue_id=QUEUE_2,
                            queue_name="Deleted Queue",
                        ),
                    ],
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t1", "t2"])
    assert queue_calls == [[QUEUE_1, QUEUE_2], [QUEUE_1], [QUEUE_2]]
    assert result["t1"][0]["queue_name"] == "Live Queue"
    assert result["t1"][0]["labels"] == {"live_label": {"value": "ok"}}
    assert result["t2"][0]["queue_name"] == "Deleted Queue"
    assert result["t2"][0]["labels"] == {"saved_label": {"value": "bad"}}


@pytest.mark.parametrize(
    "stderr",
    [
        "Error: 401 Unauthorized",
        "Error: 401 Unauthorized: token not found",
        "Error: 403 Forbidden",
        "Error: 500 Internal Server Error",
    ],
)
def test_fetch_annotations_propagates_auth_and_server_errors_from_queue_lookup(stderr: str) -> None:
    def handler(call: PupCall) -> Any:
        path, _ = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return PupExit(1, stderr)
        return {
            "data": {
                "id": "p",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": 1,
                    "annotated_interactions": [
                        _interaction("t1", [{"id": "a1", "label_values": {"k": "v"}}])
                    ],
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    with pytest.raises(ExternalError):
        fetch_annotations_by_trace_ids(fake.client(), ["t1"])


def test_duplicate_label_names_are_disambiguated_instead_of_overwritten() -> None:
    from pup_finetune.datadog.annotations import _normalize_annotation

    ann = _normalize_annotation(
        {
            "id": "a1",
            "label_values": [
                {"label_schema_id": "s1", "name_when_saved": "score", "value": 1},
                {"label_schema_id": "s2", "name_when_saved": "score", "value": 2},
                {"label_schema_id": "s2", "name_when_saved": "score", "value": 3},
                {"name_when_saved": "note", "value": "first"},
                {"name_when_saved": "note", "value": "second"},
            ],
        },
        interaction_id="i1",
        queue_id=QUEUE_1,
        queue_name="Q",
        label_schema={"s1": "score", "s2": "score"},
    )
    assert ann is not None
    assert ann["labels"] == {
        "score": {"value": 1},
        "score (s2)": {"value": 2},
        "score (2)": {"value": 3},
        "note": {"value": "first"},
        "note (2)": {"value": "second"},
    }

    mapped = _normalize_annotation(
        {"id": "a2", "label_values": {"k1": "a", "k2": "b"}},
        interaction_id="i2",
        queue_id=QUEUE_1,
        queue_name="Q",
        label_schema={"k1": "same", "k2": "same"},
    )
    assert mapped is not None
    assert mapped["labels"] == {"same": {"value": "a"}, "same (k2)": {"value": "b"}}


def test_lone_surrogates_in_annotations_are_sanitized_to_valid_utf8() -> None:
    from pup_finetune.datadog.annotations import _normalize_annotation

    ann = _normalize_annotation(
        {
            "id": "a1",
            "label_values": [
                {
                    "label_schema_id": "s1",
                    "name_when_saved": "note\ud800",
                    "value": {"k\ud800": "bad \ud800 val"},
                    "reasoning": "why \udfff",
                }
            ],
        },
        interaction_id="i1",
        queue_id=QUEUE_1,
        queue_name="Queue \ud800",
        label_schema={},
    )
    assert ann is not None
    json.dumps(ann, ensure_ascii=False).encode("utf-8")
    assert ann["queue_name"] == "Queue \\ud800"
    assert ann["labels"] == {
        "note\\ud800": {
            "value": {"k\\ud800": "bad \\ud800 val"},
            "reasoning": "why \\udfff",
        }
    }


def test_label_values_formats_deduping_and_finite_sanitization() -> None:
    wrapper = {
        "label_values": [{"label_schema_id": "k1", "name_when_saved": "wrapped", "value": "yes"}]
    }
    json_list = json.dumps([{"label_schema_id": "k2", "name_when_saved": "from_json", "value": 0}])
    json_map = json.dumps({"plain_json": "ok", "empty": ""})

    def handler(call: PupCall) -> dict[str, Any]:
        path, _ = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            return {"data": []}
        return {
            "data": {
                "id": "x",
                "type": "annotated_interactions_by_trace",
                "attributes": {
                    "total_count": 1,
                    "annotated_interactions": [
                        _interaction(
                            "t1",
                            [
                                {"id": "a1", "label_values": wrapper},
                                # Duplicate (queue_id, id) is dropped.
                                {"id": "a1", "label_values": wrapper},
                                {"id": "a2", "label_values": json_list},
                                {"id": "a3", "label_values": json_map},
                                {"id": "a4", "label_values": {"score": math.nan, "keep": 1}},
                                {
                                    "id": "a5",
                                    "label_values": [
                                        {
                                            "label_schema_id": "only_reason",
                                            "value": None,
                                            "reasoning": "Needs review",
                                        },
                                        {"label_schema_id": "all_empty", "value": ""},
                                    ],
                                },
                                {"id": "a6", "label_values": "{not-json"},
                                {"id": "a7", "label_values": []},
                            ],
                        )
                    ],
                },
            }
        }

    # Note: Pup returns JSON text, so NaN arrives via direct handler or parsed float;
    # test finite sanitization explicitly through non-finite value in a parsed response.
    fake = FakePup().on("api", handler=handler)
    result = fetch_annotations_by_trace_ids(fake.client(), ["t1"])
    anns = result["t1"]
    assert [a["id"] for a in anns] == ["a1", "a2", "a3", "a4", "a5"]
    assert anns[0]["labels"] == {"wrapped": {"value": "yes"}}
    assert anns[1]["labels"] == {"from_json": {"value": 0}}
    assert anns[2]["labels"] == {"plain_json": {"value": "ok"}}
    # NaN was sanitized to None and skipped as unset in plain mapping; keep=1 remains.
    assert anns[3]["labels"] == {"keep": {"value": 1}}
    assert anns[4]["labels"] == {"only_reason": {"value": None, "reasoning": "Needs review"}}


def test_finite_sanitization_turns_nested_nan_into_none() -> None:
    from pup_finetune.datadog.annotations import _normalize_annotation

    ann = _normalize_annotation(
        {
            "id": "a1",
            "label_values": [
                {
                    "label_schema_id": "s1",
                    "name_when_saved": "metrics",
                    "value": [1.0, math.nan, math.inf],
                }
            ],
        },
        interaction_id="i1",
        queue_id=QUEUE_1,
        queue_name="Q",
        label_schema={},
    )
    assert ann is not None
    assert ann["labels"]["metrics"]["value"] == [1.0, None, None]


@pytest.mark.parametrize(
    "payload",
    [
        "not-a-dict",
        {"data": "bad"},
        {"data": {"attributes": "bad"}},
        {"data": {"attributes": {"annotated_interactions": "bad"}}},
    ],
)
def test_fetch_annotations_by_trace_ids_rejects_malformed_response(payload: Any) -> None:
    fake = FakePup().on("api", json=payload)
    with pytest.raises(ExternalError, match="annotated interactions"):
        fetch_annotations_by_trace_ids(fake.client(), ["t1"])


# --- fetch_queue_annotations -------------------------------------------------------------


def test_fetch_queue_annotations_validates_uuid_before_calling_pup() -> None:
    fake = FakePup()
    with pytest.raises(UsageError, match="not a valid UUID"):
        fetch_queue_annotations(fake.client(), "bad-id")
    assert fake.calls == []


def test_fetch_queue_annotations_normalizes_and_counts_interactions() -> None:
    def handler(call: PupCall) -> dict[str, Any]:
        path, qs = _api_path(call)
        if path == ANNOTATION_QUEUES_PATH:
            assert qs == {"queueIds": [QUEUE_1]}
            return {"data": [_queue_item(QUEUE_1, "Quality Queue", {"l1": "quality"})]}
        assert path == f"{ANNOTATION_QUEUES_PATH}/{QUEUE_1}/annotated-interactions"
        return {
            "data": {
                "id": QUEUE_1,
                "type": "annotated_interactions",
                "attributes": {
                    "annotated_interactions": [
                        _interaction(
                            "trace-b",
                            [
                                {
                                    "id": "ann-b",
                                    "label_values": [
                                        {
                                            "label_schema_id": "l1",
                                            "value": ["Good"],
                                            "assessment": "pass",
                                        }
                                    ],
                                }
                            ],
                            interaction_id="int-b",
                            queue_id=None,
                            queue_name=None,
                        ),
                        _interaction(
                            "trace-a",
                            [
                                {
                                    "id": "ann-a",
                                    "label_values": [{"label_schema_id": "l1", "value": ["Bad"]}],
                                }
                            ],
                            interaction_id="int-a",
                            kind="experiment_trace",
                            queue_id=None,
                            queue_name=None,
                        ),
                        # Annotated trace with only empty annotations counts as unannotated.
                        _interaction(
                            "trace-unannotated",
                            [{"id": "ann-empty", "label_values": []}],
                            interaction_id="int-u",
                            queue_id=None,
                            queue_name=None,
                        ),
                        # Non-trace interaction counted separately.
                        _interaction(
                            "sess-1",
                            [{"id": "ann-s", "label_values": {"k": "v"}}],
                            interaction_id="int-s",
                            kind="session",
                            queue_id=None,
                            queue_name=None,
                        ),
                    ]
                },
            }
        }

    fake = FakePup().on("api", handler=handler)
    qa = fetch_queue_annotations(fake.client(), QUEUE_1.upper())
    assert qa.queue_id == QUEUE_1
    assert qa.queue_name == "Quality Queue"
    assert qa.trace_ids == ("trace-a", "trace-b")
    assert qa.total_interactions == 4
    assert qa.unannotated_traces == 1
    assert qa.non_trace_interactions == 1
    assert qa.annotations_by_trace["trace-b"] == [
        {
            "id": "ann-b",
            "interaction_id": "int-b",
            "queue_id": QUEUE_1,
            "queue_name": "Quality Queue",
            "labels": {"quality": {"value": ["Good"], "assessment": "pass"}},
        }
    ]
