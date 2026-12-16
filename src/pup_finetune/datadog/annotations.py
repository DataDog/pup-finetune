# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Human trace annotations through the Agent Observability Annotation API, over pup's OAuth."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode

from pup_finetune.datadog.pup import Pup
from pup_finetune.errors import ExternalError, UsageError
from pup_finetune.storage import canonical_json

ANNOTATED_INTERACTIONS_BY_TRACE_PATH = "v2/llm-obs/v1/annotated-interactions"
ANNOTATION_QUEUES_PATH = "v2/llm-obs/v1/annotation-queues"
TRACE_ID_BATCH_SIZE = 50
QUEUE_ID_BATCH_SIZE = 50
DEFAULT_PAGE_LIMIT = 100
TRACE_INTERACTION_TYPES = frozenset({"trace", "experiment_trace"})

_SOURCE = "datadog"
_NOT_FOUND = re.compile(r"(?i)(?:(?<![-\w])404(?![-\w])|\bnot\s+found\b)")
_AUTH_STATUS = re.compile(r"(?i)\b(?:401|403)\b|unauthori[sz]ed|forbidden")


@dataclass(frozen=True, slots=True)
class QueueAnnotations:
    """Annotated trace interactions read from one Datadog annotation queue."""

    queue_id: str
    queue_name: str | None
    trace_ids: tuple[str, ...]
    annotations_by_trace: dict[str, list[dict[str, Any]]]
    total_interactions: int
    unannotated_traces: int
    non_trace_interactions: int


def validate_queue_id(queue_id: str) -> str:
    """Validate and canonicalize an annotation queue UUID, or raise :class:`UsageError`."""
    text = queue_id.strip()
    try:
        parsed = uuid.UUID(text)
    except ValueError:
        parsed = None
    if parsed is None or str(parsed) != text.lower():
        raise UsageError(
            f"annotation queue id {queue_id!r} is not a valid UUID",
            hint="pass the annotation queue UUID from Datadog Agent Observability",
        )
    return str(parsed)


def fetch_queue_schemas(
    pup: Pup, queue_ids: Sequence[str], *, ignore_missing: bool = False
) -> dict[str, tuple[str | None, dict[str, str]]]:
    """Map each queue id to ``(queue_name, {label_schema_id: label_name})``."""
    unique = _unique_non_empty(queue_ids)
    if not unique:
        return {}
    schemas: dict[str, tuple[str | None, dict[str, str]]] = {}
    for chunk in _chunks(unique, QUEUE_ID_BATCH_SIZE):
        for item in _fetch_queue_schema_chunk(pup, chunk, ignore_missing=ignore_missing):
            if not isinstance(item, Mapping):
                continue
            qid = _optional_str(item.get("id"))
            attrs = item.get("attributes")
            if qid is None or not isinstance(attrs, Mapping):
                continue
            name = _optional_str(attrs.get("name"))
            schemas[qid] = (name, _extract_label_schema(attrs.get("annotation_schema")))
    return schemas


def _fetch_queue_schema_chunk(pup: Pup, chunk: Sequence[str], *, ignore_missing: bool) -> list[Any]:
    params = urlencode([("queueIds", qid) for qid in chunk])
    try:
        response = pup.api("GET", f"{ANNOTATION_QUEUES_PATH}?{params}")
    except ExternalError as exc:
        if not ignore_missing or not _is_not_found(exc):
            raise
        if len(chunk) == 1:
            return []
        items: list[Any] = []
        for qid in chunk:
            items.extend(_fetch_queue_schema_chunk(pup, [qid], ignore_missing=True))
        return items
    return _queue_items(response)


def _is_not_found(exc: ExternalError) -> bool:
    if exc.source != "pup" or "failed (exit " not in exc.message:
        return False
    detail = exc.message.partition("failed (exit ")[2]
    return _NOT_FOUND.search(detail) is not None and _AUTH_STATUS.search(detail) is None


def fetch_annotations_by_trace_ids(
    pup: Pup, trace_ids: Sequence[str], *, page_limit: int = DEFAULT_PAGE_LIMIT
) -> dict[str, list[dict[str, Any]]]:
    """Fetch and normalize human annotations for ``trace_ids``, batched and paginated."""
    unique = _unique_non_empty(trace_ids)
    if not unique:
        return {}
    if page_limit < 1:
        raise ValueError(f"page_limit must be at least 1, not {page_limit}")
    interactions: list[Mapping[str, Any]] = []
    for chunk in _chunks(unique, TRACE_ID_BATCH_SIZE):
        offset = 0
        seen_in_chunk: set[str] = set()
        while True:
            params = urlencode(
                [("contentIds", tid) for tid in chunk]
                + [("offset", str(offset)), ("limit", str(page_limit))]
            )
            response = pup.api("GET", f"{ANNOTATED_INTERACTIONS_BY_TRACE_PATH}?{params}")
            batch, total_count = _parse_interactions_response(response)
            if not batch:
                break
            new_items = 0
            for item in batch:
                key = canonical_json(_sanitize_json(item), ensure_ascii=True)
                if key in seen_in_chunk:
                    continue
                seen_in_chunk.add(key)
                new_items += 1
                if (
                    isinstance(item, Mapping)
                    and item.get("type") in TRACE_INTERACTION_TYPES
                    and _optional_str(item.get("content_id")) is not None
                ):
                    interactions.append(item)
            if new_items == 0:
                break
            offset += len(batch)
            if total_count is not None and total_count > 0:
                if offset >= total_count:
                    break
            elif len(batch) < page_limit:
                break
    queue_ids = _unique_non_empty(
        qid
        for item in interactions
        if isinstance(item.get("annotations"), list) and item["annotations"]
        if (qid := _optional_str(item.get("queue_id"))) is not None
    )
    schemas = fetch_queue_schemas(pup, queue_ids, ignore_missing=True)
    return _collect_annotations_by_trace(interactions, schemas)


def fetch_queue_annotations(pup: Pup, queue_id: str) -> QueueAnnotations:
    """Fetch queue metadata and every annotated trace interaction in ``queue_id``."""
    canonical_id = validate_queue_id(queue_id)
    schemas = fetch_queue_schemas(pup, [canonical_id])
    queue_name = schemas[canonical_id][0] if canonical_id in schemas else None
    path = f"{ANNOTATION_QUEUES_PATH}/{quote(canonical_id, safe='')}/annotated-interactions"
    response = pup.api("GET", path)
    raw_items, _ = _parse_interactions_response(response)

    trace_interactions: list[Mapping[str, Any]] = []
    seen_traces: set[str] = set()
    non_trace = 0
    for item in raw_items:
        if not isinstance(item, Mapping) or item.get("type") not in TRACE_INTERACTION_TYPES:
            non_trace += 1
            continue
        content_id = _optional_str(item.get("content_id"))
        if content_id is None:
            non_trace += 1
            continue
        seen_traces.add(content_id)
        trace_interactions.append(item)

    by_trace = _collect_annotations_by_trace(
        trace_interactions,
        schemas,
        default_queue_id=canonical_id,
        default_queue_name=queue_name,
    )
    sorted_trace_ids = tuple(sorted(by_trace))
    ordered_by_trace = {tid: by_trace[tid] for tid in sorted_trace_ids}
    unannotated = len(seen_traces) - len(sorted_trace_ids)
    return QueueAnnotations(
        queue_id=canonical_id,
        queue_name=queue_name,
        trace_ids=sorted_trace_ids,
        annotations_by_trace=ordered_by_trace,
        total_interactions=len(raw_items),
        unannotated_traces=unannotated,
        non_trace_interactions=non_trace,
    )


def _queue_items(response: object) -> list[Any]:
    if not isinstance(response, Mapping):
        raise ExternalError("the annotation queues response is not a JSON object", source=_SOURCE)
    data = response.get("data")
    if data is None:
        return []
    if not isinstance(data, list):
        raise ExternalError("the annotation queues response has no `data` list", source=_SOURCE)
    return data


def _parse_interactions_response(response: object) -> tuple[list[Any], int | None]:
    if not isinstance(response, Mapping):
        raise ExternalError(
            "the annotated interactions response is not a JSON object", source=_SOURCE
        )
    data = response.get("data")
    attrs = data.get("attributes") if isinstance(data, Mapping) else None
    if not isinstance(attrs, Mapping):
        raise ExternalError(
            "the annotated interactions response has no `data.attributes` object", source=_SOURCE
        )
    items = attrs.get("annotated_interactions")
    if items is None:
        items = []
    elif not isinstance(items, list):
        raise ExternalError(
            "the annotated interactions response has no `annotated_interactions` list",
            source=_SOURCE,
        )
    raw_total = attrs.get("total_count")
    total = raw_total if type(raw_total) is int and raw_total >= 0 else None
    return items, total


def _extract_label_schema(schema: object) -> dict[str, str]:
    if not isinstance(schema, Mapping):
        return {}
    raw_labels = schema.get("label_schemas")
    if not isinstance(raw_labels, list):
        return {}
    labels: dict[str, str] = {}
    for entry in raw_labels:
        if not isinstance(entry, Mapping):
            continue
        label_id = _optional_str(entry.get("id"))
        label_name = _optional_str(entry.get("name"))
        if label_id is not None and label_name is not None:
            labels[label_id] = label_name
    return labels


def _collect_annotations_by_trace(
    interactions: Sequence[Mapping[str, Any]],
    schemas: Mapping[str, tuple[str | None, dict[str, str]]],
    *,
    default_queue_id: str | None = None,
    default_queue_name: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    by_trace: dict[str, list[dict[str, Any]]] = {}
    seen_keys: dict[str, set[tuple[str | None, str]]] = {}
    for interaction in interactions:
        trace_id = _optional_str(interaction.get("content_id"))
        raw_annotations = interaction.get("annotations")
        if trace_id is None or not isinstance(raw_annotations, list):
            continue
        queue_id = _optional_str(interaction.get("queue_id")) or default_queue_id
        schema_entry = schemas.get(queue_id) if queue_id is not None else None
        schema_name = schema_entry[0] if schema_entry is not None else None
        label_schema = schema_entry[1] if schema_entry is not None else {}
        queue_name = (
            schema_name or _optional_str(interaction.get("queue_name")) or default_queue_name
        )
        interaction_id = _optional_str(interaction.get("id"))
        for raw_ann in raw_annotations:
            if not isinstance(raw_ann, Mapping):
                continue
            normalized = _normalize_annotation(
                raw_ann,
                interaction_id=interaction_id,
                queue_id=queue_id,
                queue_name=queue_name,
                label_schema=label_schema,
            )
            if normalized is None:
                continue
            ann_id = normalized.get("id")
            dedupe_key = (
                (queue_id, ann_id)
                if isinstance(ann_id, str) and ann_id
                else (queue_id, canonical_json(normalized))
            )
            trace_seen = seen_keys.setdefault(trace_id, set())
            if dedupe_key in trace_seen:
                continue
            trace_seen.add(dedupe_key)
            by_trace.setdefault(trace_id, []).append(normalized)
    return by_trace


def _normalize_annotation(
    annotation: Mapping[str, Any],
    *,
    interaction_id: str | None,
    queue_id: str | None,
    queue_name: str | None,
    label_schema: Mapping[str, str],
) -> dict[str, Any] | None:
    labels = _normalize_label_values(annotation.get("label_values"), label_schema)
    if not labels:
        return None
    normalized: dict[str, Any] = {}
    if ann_id := _optional_str(annotation.get("id")):
        normalized["id"] = ann_id
    if resolved_interaction := _optional_str(annotation.get("interaction_id")) or interaction_id:
        normalized["interaction_id"] = resolved_interaction
    if queue_id is not None:
        normalized["queue_id"] = queue_id
    if queue_name is not None:
        normalized["queue_name"] = queue_name
    for key in ("created_by", "created_at", "modified_at"):
        if val := _optional_str(annotation.get(key)):
            normalized[key] = val
    normalized["labels"] = labels
    sanitized: dict[str, Any] = _sanitize_json(normalized)
    return sanitized


def _normalize_label_values(
    raw: object, label_schema: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    parsed = _decode_label_values(raw)
    if isinstance(parsed, Mapping) and isinstance(parsed.get("label_values"), list):
        parsed = parsed["label_values"]
    labels: dict[str, dict[str, Any]] = {}
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, Mapping):
                continue
            schema_id = _optional_str(item.get("label_schema_id"))
            saved_name = _optional_str(item.get("name_when_saved"))
            name = (label_schema.get(schema_id) if schema_id else None) or saved_name or schema_id
            if name is None:
                continue
            value = _sanitize_json(item.get("value"))
            assessment = _optional_str(item.get("assessment"))
            reasoning = _optional_str(item.get("reasoning"))
            if _is_unset_value(value) and assessment is None and reasoning is None:
                continue
            entry: dict[str, Any] = {"value": value}
            if label_type := _optional_str(item.get("type")):
                entry["type"] = label_type
            if assessment is not None:
                entry["assessment"] = assessment
            if reasoning is not None:
                entry["reasoning"] = reasoning
            labels[_unique_label_key(labels, _clean_text(name), schema_id)] = entry
    elif isinstance(parsed, Mapping):
        for raw_key, raw_value in parsed.items():
            key = _optional_str(raw_key)
            if key is None:
                continue
            name = _clean_text(label_schema.get(key, key))
            value = _sanitize_json(raw_value)
            if _is_unset_value(value):
                continue
            labels[_unique_label_key(labels, name, key)] = {"value": value}
    return labels


def _unique_label_key(labels: Mapping[str, Any], name: str, disambiguator: str | None) -> str:
    if name not in labels:
        return name
    if disambiguator and disambiguator != name:
        candidate = f"{name} ({disambiguator})"
        if candidate not in labels:
            return candidate
    index = 2
    while (candidate := f"{name} ({index})") in labels:
        index += 1
    return candidate


def _decode_label_values(raw: object) -> object:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    return raw


def _clean_text(text: str) -> str:
    return text.encode("utf-8", errors="backslashreplace").decode("utf-8")


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {
            (_clean_text(key) if isinstance(key, str) else key): _sanitize_json(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_sanitize_json(item) for item in value]
    return value


def _is_unset_value(value: object) -> bool:
    return value is None or value == "" or value == []


def _optional_str(value: object) -> str | None:
    return _clean_text(value) if isinstance(value, str) and value.strip() else None


def _unique_non_empty(values: Iterable[object]) -> list[str]:
    return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]
