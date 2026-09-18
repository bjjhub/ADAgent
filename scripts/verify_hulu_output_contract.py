"""Focused checks for Hulu output adaptation and failed-job result retention."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = PROJECT_ROOT / "server"
for root in (PROJECT_ROOT, SERVER_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from remote_runtime.coordinator import RemoteInferenceCoordinator, RemoteJobFailure  # noqa: E402
from remote_runtime.hulu_worker import (  # noqa: E402
    HuluOutputError,
    _generate_hulu_output,
    _hulu_output_prompt,
    _normalize_visual_output,
    _processor_inputs,
    _validate_visual_output,
    _visual_context_prompt,
)
from remote_runtime.job_store import RemoteJobStore  # noqa: E402
from remote_runtime.runner import _hulu_batch_result  # noqa: E402
from src.model_gateway import StructuredModelGateway  # noqa: E402


class FakeInferenceMode:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class FakeTorch:
    @staticmethod
    def inference_mode() -> FakeInferenceMode:
        return FakeInferenceMode()


class FakeModel:
    dtype = None

    @staticmethod
    def generate(**_kwargs: object) -> object:
        return object()


class FakeProcessor:
    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.prompt = ""
        self.conversation: list[dict[str, Any]] = []

    def __call__(self, *, conversation: list[dict[str, Any]], **_kwargs: object) -> dict[str, Any]:
        self.conversation = conversation
        self.prompt = str(conversation[0]["content"][-1]["text"])
        return {"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}

    def batch_decode(self, _generated: object, *, use_think: bool, **_kwargs: object) -> list[str]:
        return [f"thinking\n{self.raw}" if use_think else self.raw]


class FailedRunner:
    async def run(self, **_kwargs: object) -> dict[str, Any]:
        result = {
            "batch_status": "FAILED",
            "completed_count": 0,
            "failed_count": 1,
            "results": [{"status": "failed", "raw_output": "original", "error": "HULU_NON_JSON_OUTPUT"}],
        }
        raise RemoteJobFailure("HULU_BATCH_FAILED", result=result)

    async def status(self) -> dict[str, Any]:
        return {}

    async def shutdown(self) -> None:
        return None


def _generate(raw: str, refs: list[str]) -> tuple[str, dict[str, Any], FakeProcessor]:
    processor = FakeProcessor(raw)
    _raw_with_think, original, parsed, _budget = _generate_hulu_output(
        processor=processor,
        model=FakeModel(),
        torch=FakeTorch(),
        image_paths=["scan.nii.gz" for _ in refs],
        prompt="Observe the selected images.",
        nii_num_slices=64,
        nii_axis=2,
        position_window_tokens=40960,
        max_output_tokens=256,
        preprocessor_max_input_tokens=40960,
        safety_margin_tokens=512,
        minimum_output_tokens=1,
        task_timeout=60,
        modality="MRI",
        input_refs=refs,
    )
    return original, parsed, processor


def _observation(ref: str, *, modality: str = "MRI", region: str = "HIPPOCAMPUS") -> dict[str, Any]:
    return {
        "artifact_ref": ref,
        "modality": modality,
        "region": region,
        "laterality": "BILATERAL",
        "assessability": "ASSESSABLE",
        "observation": "双侧目标结构可见，未见明显左右不对称。",
        "visual_evidence": "轴位目标层面可直接比较双侧轮廓。",
        "confidence": "MODERATE",
        "qc_issues": [],
    }


async def _verify_failed_job_result() -> None:
    with tempfile.TemporaryDirectory() as raw:
        store = RemoteJobStore(Path(raw), retention_seconds=60)
        coordinator = RemoteInferenceCoordinator(store=store, runner=FailedRunner())
        coordinator.submit(
            request_id="REQ_0123456789abcdef",
            kind="IMAGING_BATCH",
            payload={"case_id": "C1"},
            case_id="C1",
        )
        await asyncio.gather(*tuple(coordinator._tasks))
        record = store.get("REQ_0123456789abcdef")
        assert record.status == "FAILED"
        assert record.error == {"code": "HULU_BATCH_FAILED"}
        assert record.result is not None
        assert record.result["results"][0]["raw_output"] == "original"


def _verify_client_failed_result() -> None:
    gateway = object.__new__(StructuredModelGateway)
    gateway.config = {"job_timeout_seconds": 1, "poll_interval_seconds": 0}
    gateway._headers = lambda: {}
    gateway._write_job_journal = lambda *_args, **_kwargs: None
    original_get = httpx.get

    class Response:
        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict[str, Any]:
            return {
                "status": "FAILED",
                "error": {"code": "HULU_BATCH_FAILED"},
                "result": {"results": [{"status": "failed", "raw_output": "original"}]},
            }

    httpx.get = lambda *_args, **_kwargs: Response()
    try:
        result = gateway._wait_job(
            "http://127.0.0.1:8100",
            "REQ_0123456789abcdef",
            1,
            return_result_on_failure=True,
        )
    finally:
        httpx.get = original_get
    assert result["results"][0]["raw_output"] == "original"


def main() -> int:
    refs = ["image_mri_001", "image_mask_002"]
    prompt = _hulu_output_prompt("Observe.", refs)
    assert "answer 是非空字符串" in prompt
    assert "observations 是结构化观察数组" in prompt
    assert json.dumps(refs, ensure_ascii=False) in prompt
    png_processor = FakeProcessor("{}")
    _processor_inputs(
        png_processor, image_paths=["overlay.png"], prompt="observe",
        nii_num_slices=64, nii_axis=2,
    )
    image_item = png_processor.conversation[0]["content"][0]
    assert image_item == {"type": "image", "image": {"image_path": "overlay.png"}}
    visual_prompt = _visual_context_prompt("observe", [{
        "artifact_ref": "image_001", "role": "SUVR map", "source_kind": "DERIVED",
        "modality": "ABETA_PET", "space": "MRI", "region": "PRECUNEUS",
        "display": {"target_laterality": "LEFT", "unit": "ratio"},
    }])
    assert all(value in visual_prompt for value in ("SUVR map", "PRECUNEUS", "LEFT", "ratio"))

    detailed = {
        "answer": "已逐输入完成海马视觉复核。",
        "findings": ["双侧海马均已观察。"],
        "observations": [_observation(ref) for ref in refs],
        "used_inputs": refs,
        "limitations": ["需要结合临床信息"],
    }
    original, adapted, processor = _generate(json.dumps(detailed, ensure_ascii=False), refs)
    assert json.loads(original) == detailed
    assert adapted == detailed
    assert json.dumps(refs, ensure_ascii=False) in processor.prompt

    valid = dict(detailed)
    assert _normalize_visual_output(valid, input_refs=refs) == valid

    missing_limitations = {
        "answer": "ok",
        "findings": ["finding"],
        "observations": [_observation(ref) for ref in refs],
        "used_inputs": refs,
    }
    assert _normalize_visual_output(missing_limitations, input_refs=refs) == {
        **missing_limitations,
        "limitations": [],
    }

    try:
        _normalize_visual_output({**missing_limitations, "limitations": None}, input_refs=refs)
    except ValueError as exc:
        assert str(exc) == "HULU_OUTPUT_SCHEMA_MISMATCH"
    else:
        raise AssertionError("invalid limitations value was accepted")

    generic = {
        "answer": "MRI存在萎缩。",
        "findings": ["存在萎缩"],
        "used_inputs": refs,
        "limitations": [],
    }
    try:
        _generate(json.dumps(generic, ensure_ascii=False), refs)
    except HuluOutputError as exc:
        assert str(exc) == "HULU_OUTPUT_SCHEMA_MISMATCH"
    else:
        raise AssertionError("generic visual output without observations was accepted")

    wrong_modality = dict(detailed)
    wrong_modality["observations"] = [_observation(ref, modality="FDG_PET") for ref in refs]
    try:
        _validate_visual_output("MRI", wrong_modality, input_refs=refs, target_regions=["HIPPOCAMPUS"])
    except ValueError as exc:
        assert str(exc) == "HULU_OUTPUT_MODALITY_INVALID"
    else:
        raise AssertionError("observation modality mismatch was accepted")

    missing_region = dict(detailed)
    try:
        _validate_visual_output(
            "MRI", missing_region, input_refs=refs,
            target_regions=["HIPPOCAMPUS", "ENTORHINAL_CORTEX"],
        )
    except ValueError as exc:
        assert str(exc).startswith("HULU_OUTPUT_COVERAGE_INCOMPLETE")
    else:
        raise AssertionError("incomplete target-region coverage was accepted")

    invalid_raw = "not JSON at all"
    try:
        _generate(invalid_raw, ["image_mri_001"])
    except HuluOutputError as exc:
        assert str(exc) == "HULU_NON_JSON_OUTPUT"
        assert exc.raw == invalid_raw
        assert invalid_raw in exc.raw_with_think
    else:
        raise AssertionError("unparseable Hulu output was accepted")

    try:
        _normalize_visual_output(
            {
                "answer": "x", "findings": [{"nested": "value"}],
                "observations": [_observation("image_mri_001")],
                "used_inputs": [], "limitations": [],
            },
            input_refs=["image_mri_001"],
        )
    except ValueError as exc:
        assert str(exc) == "HULU_OUTPUT_SCHEMA_MISMATCH"
    else:
        raise AssertionError("unreliable findings structure was accepted")

    partial = _hulu_batch_result("C1", [{"status": "completed"}, {"status": "failed"}])
    assert partial["batch_status"] == "PARTIAL"
    assert partial["completed_count"] == 1 and partial["failed_count"] == 1
    assert _hulu_batch_result("C1", [{"status": "completed"}])["batch_status"] == "COMPLETED"
    assert _hulu_batch_result("C1", [{"status": "failed"}])["batch_status"] == "FAILED"

    asyncio.run(_verify_failed_job_result())
    _verify_client_failed_result()
    print(json.dumps({"status": "PASS", "kind": "HULU_OUTPUT_CONTRACT"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
