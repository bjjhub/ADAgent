"""Deterministic token-policy checks; no model or GPU is loaded."""

from __future__ import annotations

import json

from remote_runtime.hulu_worker import (
    _configure_processor_token_limit,
    _hulu_token_budget,
)
from remote_runtime.model_config import ModelSchedulingConfig
from remote_runtime.model_manager import _append_vllm_model_args
from remote_runtime.structured_diagnostics import (
    StructuredRuntimeError,
    preflight_structured_payload,
)


def _count_messages(messages: list[dict]) -> int:
    return sum(len(str(item.get("content") or "")) for item in messages)


def _count_text(value: str) -> int:
    return len(value)


def _payload(content: object, *, legacy_max: int | None = None) -> dict:
    value = {
        "request_id": "REQ_0123456789abcdef0123456789abcdef",
        "purpose": "PLAN",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": json.dumps(content, separators=(",", ":"))},
        ],
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        "temperature": 0.1,
        "output_policy": "MAX_REMAINING",
    }
    if legacy_max is not None:
        value["max_tokens"] = legacy_max
    return value


class _ShapeValue:
    def __init__(self, *shape: int) -> None:
        self.shape = shape


class _Tokenizer:
    def __init__(self) -> None:
        self.model_max_length = 16384
        self.init_kwargs = {"model_max_length": 16384}


class _Processor:
    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()


def main() -> int:
    deployment = ModelSchedulingConfig()
    assert deployment.baichuan_target_total_window_tokens == 131072
    assert deployment.baichuan_max_model_len == 65536
    assert deployment.baichuan_engine_mode == "v1"
    assert deployment.baichuan_structured_output_backend == "auto"
    assert deployment.baichuan_quantization == "gptq_marlin"
    assert deployment.baichuan_trust_remote_code is True
    assert deployment.baichuan_generation_config == "vllm"
    assert deployment.baichuan_disable_log_requests is True
    assert deployment.medgemma_structured_output_backend == "auto"
    assert deployment.medgemma_target_total_window_tokens == 131072
    assert deployment.medgemma_max_model_len == 131072
    assert deployment.medgemma_max_output_tokens == 8192
    assert deployment.medgemma_quantization == "compressed-tensors"
    argv = ["vllm", "serve", "checkpoint"]
    _append_vllm_model_args(argv, dtype="auto", quantization="compressed-tensors")
    assert argv[-4:] == ["--dtype", "auto", "--quantization", "compressed-tensors"]

    baichuan, baichuan_diag = preflight_structured_payload(
        _payload({"case": "x"}, legacy_max=512),
        count_messages=_count_messages,
        count_text=_count_text,
        model_max_context=65536,
        model_max_output_tokens=131072,
        safety_margin=256,
    )
    expected_baichuan = 65536 - baichuan_diag["complete_input_tokens"] - 256
    assert baichuan["max_tokens"] == expected_baichuan
    assert baichuan_diag["legacy_requested_max_tokens_ignored"] == 512

    medgemma, medgemma_diag = preflight_structured_payload(
        _payload({"case": "x"}),
        count_messages=_count_messages,
        count_text=_count_text,
        model_max_context=131072,
        model_max_output_tokens=8192,
        safety_margin=256,
    )
    assert medgemma["max_tokens"] == 8192
    assert medgemma_diag["max_output_tokens"] == 8192

    stage_payload = _payload({"case": "x"})
    stage_payload["purpose"] = "PLANNER_STEP"
    stage_payload["output_policy"] = "STAGE_AWARE"
    stage_payload["stage_max_output_tokens"] = 4096
    stage_aware, stage_diag = preflight_structured_payload(
        stage_payload,
        count_messages=_count_messages,
        count_text=_count_text,
        model_max_context=65536,
        model_max_output_tokens=131072,
        safety_margin=512,
    )
    assert stage_aware["max_tokens"] == 4096
    assert stage_diag["stage_output_limit_tokens"] == 4096

    duplicate_payload = _payload(
        {
            "evidence": [{"evidence_id": "EVID_A", "value": 27}] * 2,
            "artifacts": [
                {"artifact_ref": "A", "processing_summary": "x" * 150},
                {"artifact_ref": "B", "processing_summary": "x" * 150},
            ],
        }
    )
    reduced, reduced_diag = preflight_structured_payload(
        duplicate_payload,
        count_messages=_count_messages,
        count_text=_count_text,
        model_max_context=500,
        model_max_output_tokens=500,
        safety_margin=64,
    )
    assert reduced_diag["compression_applied"] is True
    assert reduced_diag["compression_categories"]
    assert "EVID_A" in reduced["messages"][-1]["content"]

    try:
        preflight_structured_payload(
            _payload({"evidence": [{"evidence_id": "EVID_A", "value": "x" * 500}]}),
            count_messages=_count_messages,
            count_text=_count_text,
            model_max_context=300,
            model_max_output_tokens=300,
            safety_margin=64,
        )
    except StructuredRuntimeError as exc:
        assert exc.code == "CONTEXT_LIMIT_EXCEEDED"
        assert exc.diagnostics["reason"] == "EVIDENCE_PRESERVING_CONTEXT_PROCESSING_EXHAUSTED"
    else:
        raise AssertionError("evidence-bearing over-limit request must fail")

    processor = _Processor()
    audit = _configure_processor_token_limit(processor, target_limit=40960, legacy_limit=16384)
    assert audit["legacy_limit_detected"] is True
    assert processor.tokenizer.model_max_length == 40960
    hulu = _hulu_token_budget(
        {"input_ids": _ShapeValue(1, 20000), "attention_mask": _ShapeValue(1, 20000)},
        position_window_tokens=40960,
        max_output_tokens=40960,
        preprocessor_max_input_tokens=40960,
        safety_margin_tokens=256,
        minimum_output_tokens=1,
    )
    assert hulu["input_tokens"] == 20000
    assert hulu["max_output_tokens"] == 20704

    try:
        _hulu_token_budget(
            {"input_ids": _ShapeValue(1, 40800)},
            position_window_tokens=40960,
            max_output_tokens=40960,
            preprocessor_max_input_tokens=40960,
            safety_margin_tokens=256,
            minimum_output_tokens=1,
        )
    except ValueError as exc:
        assert str(exc).startswith("HULU_CONTEXT_LIMIT_EXCEEDED")
    else:
        raise AssertionError("Hulu negative remaining budget must fail")

    print(
        json.dumps(
            {
                "status": "PASS",
                "kind": "TOKEN_POLICY_CONTRACT_ONLY",
                "baichuan_max_output": baichuan["max_tokens"],
                "medgemma_max_output": medgemma["max_tokens"],
                "hulu_max_output": hulu["max_output_tokens"],
                "planner_stage_max_output": stage_aware["max_tokens"],
                "runtime_hardware_validated": False,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
