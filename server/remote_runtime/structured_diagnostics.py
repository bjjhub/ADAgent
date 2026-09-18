"""Structured-generation diagnostics and deterministic context-budget control."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any


STRUCTURED_ERROR_CODES = frozenset(
    {
        "JSON_PARSE_FAILED",
        "STRUCTURE_VALIDATION_FAILED",
        "DATA_MODEL_VALIDATION_FAILED",
        "OUTPUT_TRUNCATED",
        "CONTEXT_LIMIT_EXCEEDED",
        "REMOTE_TIMEOUT",
        "REMOTE_UNAVAILABLE",
        "SEMANTIC_VALIDATION_FAILED",
    }
)


class StructuredRuntimeError(RuntimeError):
    """Safe typed failure whose detailed metadata belongs in the controlled JobRecord."""

    def __init__(self, code: str, diagnostics: Mapping[str, Any]) -> None:
        if code not in STRUCTURED_ERROR_CODES:
            raise ValueError(f"unsupported structured error code: {code}")
        super().__init__(code)
        self.code = code
        self.diagnostics = dict(diagnostics)


def preflight_structured_payload(
    payload: Mapping[str, Any],
    *,
    count_messages: Callable[[Sequence[Mapping[str, Any]]], int],
    count_text: Callable[[str], int],
    model_max_context: int,
    model_max_output_tokens: int,
    safety_margin: int = 256,
    minimum_output_tokens: int = 1,
    max_unbounded_string_characters: int = 4096,
    max_unbounded_array_items: int = 64,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute the largest safe output from one complete, non-duplicated input."""

    prepared = copy.deepcopy(dict(payload))
    output_policy = str(prepared.pop("output_policy", "STAGE_AWARE"))
    stage_max_output_tokens = prepared.pop("stage_max_output_tokens", None)
    legacy_requested_max = prepared.pop("max_tokens", None)
    if output_policy not in {"STAGE_AWARE", "MAX_REMAINING"}:
        raise StructuredRuntimeError(
            "CONTEXT_LIMIT_EXCEEDED",
            {"reason": "OUTPUT_POLICY_UNSUPPORTED", "output_policy": output_policy},
        )
    if output_policy == "STAGE_AWARE" and (stage_max_output_tokens is None or int(stage_max_output_tokens) <= 0):
        raise StructuredRuntimeError(
            "CONTEXT_LIMIT_EXCEEDED",
            {"reason": "STAGE_OUTPUT_LIMIT_REQUIRED", "output_policy": output_policy},
        )
    if model_max_context <= 0 or model_max_output_tokens <= 0 or min(
        minimum_output_tokens, max_unbounded_string_characters, max_unbounded_array_items
    ) <= 0 or safety_margin < 0:
        raise StructuredRuntimeError(
            "CONTEXT_LIMIT_EXCEEDED",
            {"reason": "TOKEN_POLICY_INVALID"},
        )
    messages = [dict(item) for item in prepared.get("messages", ())]
    prepared["messages"] = messages
    bounded_schema, schema_bounds = _apply_default_schema_bounds(
        prepared.get("schema", {}),
        max_string_characters=max_unbounded_string_characters,
        max_array_items=max_unbounded_array_items,
    )
    prepared["schema"] = bounded_schema
    schema_text = _canonical_json(bounded_schema)
    schema_tokens = count_text(schema_text)
    before_tokens = count_messages(messages)
    diagnostics: dict[str, Any] = {
        "output_policy": output_policy,
        "input_tokens_before_compression": before_tokens,
        "input_tokens": before_tokens,
        "schema_tokens": schema_tokens,
        "schema_counted_once": True,
        "complete_input_tokens": before_tokens + schema_tokens,
        "model_output_limit_tokens": model_max_output_tokens,
        "stage_output_limit_tokens": stage_max_output_tokens,
        "model_max_context": model_max_context,
        "safety_margin_tokens": safety_margin,
        "minimum_output_tokens": minimum_output_tokens,
        "legacy_requested_max_tokens_ignored": legacy_requested_max,
        "schema_bounds": schema_bounds,
        "compression_applied": False,
        "compression_categories": [],
    }

    def apply_budget(input_tokens: int) -> bool:
        remaining = model_max_context - input_tokens - schema_tokens - safety_margin
        diagnostics["input_tokens"] = input_tokens
        diagnostics["complete_input_tokens"] = input_tokens + schema_tokens
        diagnostics["remaining_window_tokens"] = remaining
        if remaining < minimum_output_tokens:
            return False
        limits = [model_max_output_tokens, remaining]
        if output_policy == "STAGE_AWARE":
            limits.append(int(stage_max_output_tokens))
        effective = min(limits)
        if effective < minimum_output_tokens:
            return False
        prepared["max_tokens"] = effective
        diagnostics["max_output_tokens"] = effective
        diagnostics["budget_formula"] = (
            "min(stage_limit,model_output_limit,model_window-complete_input-safety_margin)"
            if output_policy == "STAGE_AWARE"
            else "min(model_output_limit,model_window-complete_input-safety_margin)"
        )
        return True

    if apply_budget(before_tokens):
        return prepared, diagnostics

    user_index, user_payload = _find_json_user_payload(messages)
    if user_payload is not None:
        # The runtime may remove only exact duplicates or repeated processing
        # metadata. ROI rows, references, QC, values, and comparisons stay intact.
        transforms = (
            ("repeated_processing_metadata", _drop_repeated_metadata),
            ("duplicate_records", _deduplicate_collections),
        )
        for category, transform in transforms:
            user_payload, changed = transform(user_payload)
            if not changed:
                continue
            messages[user_index]["content"] = _canonical_json(user_payload)
            diagnostics["compression_categories"].append(category)
            current = count_messages(messages)
            if apply_budget(current):
                diagnostics["compression_applied"] = True
                return prepared, diagnostics
    diagnostics["input_tokens"] = count_messages(messages)
    diagnostics["complete_input_tokens"] = diagnostics["input_tokens"] + schema_tokens
    diagnostics["remaining_window_tokens"] = (
        model_max_context - diagnostics["complete_input_tokens"] - safety_margin
    )
    diagnostics["compression_applied"] = bool(diagnostics["compression_categories"])
    diagnostics["reason"] = "EVIDENCE_PRESERVING_CONTEXT_PROCESSING_EXHAUSTED"
    raise StructuredRuntimeError("CONTEXT_LIMIT_EXCEEDED", diagnostics)


def _apply_default_schema_bounds(
    schema: Any,
    *,
    max_string_characters: int,
    max_array_items: int,
) -> tuple[Any, dict[str, int]]:
    """Bound only unconstrained JSON containers before guided decoding."""

    value = copy.deepcopy(schema)
    counts = {"string_max_length_injected": 0, "array_max_items_injected": 0}

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            schema_type = item.get("type")
            types = set(schema_type) if isinstance(schema_type, list) else {schema_type}
            if "string" in types and not any(key in item for key in ("maxLength", "enum", "const", "pattern")):
                item["maxLength"] = max_string_characters
                counts["string_max_length_injected"] += 1
            if "array" in types and "maxItems" not in item:
                item["maxItems"] = max_array_items
                counts["array_max_items_injected"] += 1
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value)
    return value, counts


_REPEATED_METADATA_KEYS = frozenset(
    {
        "processing_summary",
        "processing",
        "derived_artifacts",
        "derived_artifact_inventory",
        "registrations",
        "prompt",
        "response",
    }
)


def _drop_repeated_metadata(value: Any) -> tuple[Any, bool]:
    changed = False
    seen: set[tuple[str, str]] = set()

    def visit(item: Any) -> Any:
        nonlocal changed
        if isinstance(item, Mapping):
            result: dict[str, Any] = {}
            for key, nested in item.items():
                if str(key) in _REPEATED_METADATA_KEYS:
                    identity = (str(key), _canonical_json(nested))
                    if identity in seen:
                        changed = True
                        continue
                    seen.add(identity)
                result[str(key)] = visit(nested)
            return result
        if isinstance(item, list):
            return [visit(nested) for nested in item]
        return item

    return visit(value), changed


def _deduplicate_collections(value: Any) -> tuple[Any, bool]:
    changed = False

    def visit(item: Any) -> Any:
        nonlocal changed
        if isinstance(item, Mapping):
            return {str(key): visit(nested) for key, nested in item.items()}
        if isinstance(item, list):
            result: list[Any] = []
            seen: set[str] = set()
            for nested in item:
                normalized = visit(nested)
                identity = _canonical_json(normalized)
                if identity in seen:
                    changed = True
                    continue
                seen.add(identity)
                result.append(normalized)
            return result
        return item

    return visit(value), changed


def _find_json_user_payload(messages: list[dict[str, Any]]) -> tuple[int, Any | None]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "user" or not isinstance(message.get("content"), str):
            continue
        try:
            return index, json.loads(message["content"])
        except json.JSONDecodeError:
            return index, None
    return -1, None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
