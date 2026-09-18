"""Local contract checks for the GPU quantitative route; no external tools run."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = PROJECT_ROOT / "server"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from remote_runtime.quantitative_runner import (  # noqa: E402
    QuantitativeRuntimeError,
    resolve_quantitative_artifact,
)
from remote_runtime.schemas import QuantitativeAnalysisRequest  # noqa: E402
import remote_runtime.runner as runner_module  # noqa: E402


class FakeModelManager:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    @asynccontextmanager
    async def execution_lease(self, *, case_id: str):
        self.events.append(f"lease:{case_id}:enter")
        try:
            yield
        finally:
            self.events.append(f"lease:{case_id}:exit")

    async def recover_to_none(self) -> None:
        self.events.append("recover_to_none")

    async def wait_gpu_free(self) -> None:
        self.events.append("gpu_free")


async def verify_runner(root: Path) -> list[str]:
    upload_root = root / "uploads"
    upload_root.mkdir(parents=True)
    file_id = "file_abcdefghijklmnopqrstuvwxyz123456"
    (upload_root / f"{file_id}.nii.gz").write_bytes(b"contract")
    events: list[str] = []
    runner = object.__new__(runner_module.GpuInferenceRunner)
    runner.runtime_config = SimpleNamespace(upload_root=str(upload_root))
    runner.model_manager = FakeModelManager(events)
    original = runner_module.run_quantitative_pipeline

    def fake_pipeline(**kwargs):
        events.append("engine")
        assert kwargs["inputs"]["MRI"].name == f"{file_id}.nii.gz"
        assert kwargs["operation"] == "MRI_ANALYZE"
        assert kwargs["requested_regions"] == ["LEFT_HIPPOCAMPUS"]
        return {"analysis_run_id": kwargs["request_id"]}

    runner_module.run_quantitative_pipeline = fake_pipeline
    try:
        result = await runner._quantitative({
            "request_id": "REQ_0123456789abcdef",
            "case_id": "C1",
            "visit_id": "V1",
            "inputs": [{"modality": "MRI", "file_id": file_id}],
            "operation": "MRI_ANALYZE",
            "requested_regions": ["LEFT_HIPPOCAMPUS"],
        })
    finally:
        runner_module.run_quantitative_pipeline = original
    assert result["analysis_run_id"] == "REQ_0123456789abcdef"
    assert events == ["lease:C1:enter", "recover_to_none", "engine", "gpu_free", "lease:C1:exit"]
    return events


def main() -> int:
    file_id = "file_abcdefghijklmnopqrstuvwxyz123456"
    request = QuantitativeAnalysisRequest.model_validate({
        "request_id": "REQ_0123456789abcdef",
        "case_id": "C1",
        "inputs": [{"modality": "MRI", "file_id": file_id}],
        "operation": "MRI_ANALYZE",
    })
    assert request.inputs[0].modality == "MRI"
    assert request.operation == "MRI_ANALYZE"
    for invalid in (
        [{"modality": "ABETA_PET", "file_id": file_id}],
        [{"modality": "MRI", "file_id": file_id}, {"modality": "MRI", "file_id": file_id}],
    ):
        try:
            QuantitativeAnalysisRequest.model_validate({"request_id": "REQ_0123456789abcdef", "case_id": "C1", "inputs": invalid})
        except ValidationError:
            pass
        else:
            raise AssertionError("invalid quantitative input was accepted")
    try:
        QuantitativeAnalysisRequest.model_validate({
            "request_id": "REQ_0123456789abcdef", "case_id": "C1",
            "inputs": [{"modality": "MRI", "file_id": file_id}],
            "operation": "ABETA_PET_QUANTIFY",
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("operation/input mismatch was accepted")

    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        request_id = "REQ_0123456789abcdef"
        artifact_id = "artifact_abcdefghijklmnopqrstuvwxyz123456"
        run_root = root / request_id
        run_root.mkdir()
        artifact = run_root / "stats.csv"
        artifact.write_bytes(b"roi,value\n")
        manifest = {
            "artifacts": [{
                "artifact_id": artifact_id,
                "server_path": str(artifact),
                "filename": artifact.name,
                "size_bytes": artifact.stat().st_size,
            }]
        }
        (run_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        resolved, _ = resolve_quantitative_artifact(root, request_id, artifact_id)
        assert resolved == artifact.resolve()
        try:
            resolve_quantitative_artifact(root, "REQ_../../escape", artifact_id)
        except QuantitativeRuntimeError as exc:
            assert exc.code == "REMOTE_QUANTITATIVE_ARTIFACT_ID_INVALID"
        else:
            raise AssertionError("unsafe request id was accepted")
        events = asyncio.run(verify_runner(root / "runner"))

    print(json.dumps({"status": "PASS", "kind": "REMOTE_QUANTITATIVE_CONTRACT", "events": events}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
