"""本地 HTTP 合同测试；不生成诊断结果，不冒充真实模型验收。"""

from __future__ import annotations

import json
import tempfile
import threading
from copy import deepcopy
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.config_loader import load_project_config
from src.model_gateway import StructuredModelGateway
from src.skill_registry import WorkbenchSkillRegistry
from src.dynamic_workflow import _model_safe, _planner_manifest, _validate_actions
from src.case_state import CaseState
from src.domain import CaseSpec
from src.dynamic_tool_adapter import DynamicToolAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    jobs: dict[str, str] = {}
    artifact = b"region,value\nLeft-Hippocampus,3.2\n"

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def _json(self, value: dict) -> None:
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            chunks: list[bytes] = []
            while True:
                size = int(self.rfile.readline().strip().split(b";", 1)[0], 16)
                if size == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)
            return b"".join(chunks)
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def do_GET(self) -> None:  # noqa: N802
        self.calls.append({"method": "GET", "path": self.path})
        if self.path == "/health":
            return self._json({"status": "ok"})
        if self.path == "/status":
            return self._json({"active_model": None, "model_status": "NONE", "model_healthy": False, "gpu_id": 0, "available_models": ["baichuan", "hulu_med", "medgemma"]})
        if self.path.startswith("/jobs/"):
            job_id = self.path.rsplit("/", 1)[-1]
            kind = self.jobs[job_id]
            if kind == "imaging/batch":
                result = {"case_id": "contract-case", "results": [{"task_id": "T1", "status": "completed", "parsed_output": {"observations": [], "qc": [], "limitations": []}}]}
            elif kind == "quantitative":
                result = {
                    "analysis_run_id": job_id,
                    "pipeline": {
                        "extracted_features": {
                            "mri": {"roi_rows": [{"region_name": "Left-Hippocampus", "label_id": 17, "voxel_count": 3200, "volume_mm3": 3200, "qc_status": "PASS"}]},
                            "abeta_pet": {"roi_rows": [{"region_name": "Left-Hippocampus", "label_id": 17, "voxel_count": 3200, "pet_mean": 1.4, "suvr_value": 1.2, "qc_status": "PASS"}]},
                            "processing": {
                                "registered_modalities": {"ABETA_PET": {"status": "PASS", "registration_qc": {"status": "PASS"}}},
                                "metrics": {"ABETA_PET": {"suvr_profile_id": "ABETA_WHOLE_CEREBELLUM_SUVR_V1"}},
                            },
                        },
                        "qc_summary": {"overall_status": "PASS", "fastsurfer_execution": "COMPLETED", "ants_execution": "COMPLETED"},
                        "warnings": [],
                    },
                    "artifacts": [{"artifact_id": "artifact_abcdefghijklmnopqrstuvwxyz123456", "purpose": "mri_fastsurfer_stats", "filename": "mri_fastsurfer_stats.csv", "size_bytes": len(self.artifact), "mime_type": "text/csv", "modality": "MRI"}],
                }
            else:
                result = {"data": {"ok": True}}
            return self._json({"job_id": job_id, "request_id": job_id, "status": "COMPLETED", "result": result})
        if self.path.startswith("/artifacts/"):
            self.calls.append({"method": "GET_ARTIFACT", "path": self.path})
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(len(self.artifact)))
            self.end_headers()
            self.wfile.write(self.artifact)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/files/upload":
            body = self._read_body()
            self.calls.append({"method": "POST", "path": self.path, "filename": self.headers["X-Filename"], "size": len(body)})
            return self._json({"file_id": "file_abcdefghijklmnopqrstuvwxyz123456", "format": "NIFTI_GZ", "size_bytes": len(body)})
        payload = json.loads(self._read_body())
        self.calls.append({"method": "POST", "path": self.path, "payload": payload})
        self.jobs[payload["request_id"]] = self.path.lstrip("/")
        self._json({"job_id": payload["request_id"], "status": "QUEUED"})


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = deepcopy(load_project_config(PROJECT_ROOT))
        registry = WorkbenchSkillRegistry(config)
        sanitized = _planner_manifest({"case_id": "C", "visit_id": "V", "clinical": {"status": "AVAILABLE", "record": {"mmse": 28}, "path": "F:/secret.csv"}, "modalities": {"MRI": {"status": "AVAILABLE", "path": "F:/secret.nii.gz"}}, "input_errors": []})
        assert "F:/secret" not in json.dumps(sanitized)
        assert "path" not in json.dumps(_model_safe({"nested": {"image_path": "F:/secret.nii", "value": 1}}))
        clinical_catalog = registry.catalog(available_modalities={"CLINICAL_RECORD"}, enabled_targets={"LOCAL_HANDLER"}, planner_only=True)
        state = CaseState(case="C", visit="V", clinical={"mmse": 28})
        validated = _validate_actions([{"tool": "clinical.read", "question": "读取认知信息", "inputs": [], "parameters": {"fields": ["mmse"]}, "reason": "建立临床背景"}], state=state, registry=registry, catalog=clinical_catalog, limit=2)
        assert [item["tool"] for item in validated] == ["clinical.read"]
        config["models"].update({"enabled": True, "backend": "workbench_remote", "base_url": f"http://127.0.0.1:{server.server_port}", "request_timeout_seconds": 2, "job_timeout_seconds": 3, "poll_interval_seconds": 0.01})
        with tempfile.TemporaryDirectory() as raw:
            gateway = StructuredModelGateway(config, Path(raw) / "trace")
            assert gateway.health()["control_plane"] == "ONLINE"
            schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
            for purpose in ("BACKGROUND", "MEDICAL_EXPLANATION", "FINAL_DECISION", "PLANNER_STEP", "REFLECTION", "CONTEXT_SUMMARY"):
                assert gateway.generate(
                    purpose=purpose,
                    system_prompt="contract",
                    payload={"clinical_date": datetime(2017, 4, 24)},
                    schema=schema,
                ) == {"ok": True}
            structured_call = next(item for item in Handler.calls if item["path"] == "/planner")
            structured_payload = json.loads(structured_call["payload"]["messages"][1]["content"])
            assert structured_payload["clinical_date"] == "2017-04-24T00:00:00"
            knowledge_request = json.loads((Path(raw) / "trace" / "model_002_medical_explanation" / "request.json").read_text(encoding="utf-8"))
            imaging_request = json.loads((Path(raw) / "trace" / "model_004_planner_step" / "request.json").read_text(encoding="utf-8"))
            reflection_request = json.loads((Path(raw) / "trace" / "model_005_reflection" / "request.json").read_text(encoding="utf-8"))
            report_request = json.loads((Path(raw) / "trace" / "model_006_context_summary" / "request.json").read_text(encoding="utf-8"))
            for request in (knowledge_request, imaging_request, reflection_request, report_request):
                assert request["output_policy"] == "STAGE_AWARE"
                assert request["stage_max_output_tokens"] > 0
                assert "max_tokens" not in request
            image = Path(raw) / "scan.nii.gz"
            image.write_bytes(b"nifti-contract-only")
            result = gateway.run_hulu_batch(case_id="contract-case", tasks=[{"task_id": "T1", "artifact_ref": "image_001", "modality": "MRI", "inputs": [{"artifact_ref": "image_001", "image_path": str(image), "role": "raw", "source_kind": "RAW", "modality": "MRI"}], "prompt": "observe", "output_schema": {"type": "object"}}])
            assert result["results"][0]["task_id"] == "T1"
            imaging_call = next(item for item in Handler.calls if item["path"] == "/imaging/batch")
            serialized = json.dumps(imaging_call["payload"])
            assert str(image) not in serialized and "file_id" in serialized
            pet = Path(raw) / "abeta.nii.gz"
            pet.write_bytes(b"pet-contract-only")
            state = CaseState(case="contract-case", visit="V1", clinical={})
            mri_id = state.add_file(image, modality="MRI", source_kind="ORIGINAL", purpose="raw")
            pet_id = state.add_file(pet, modality="ABETA_PET", source_kind="ORIGINAL", purpose="raw")
            adapter = DynamicToolAdapter(
                PROJECT_ROOT,
                config,
                CaseSpec(case_id="contract-case", visit_id="V1", mri_path=image, abeta_pet_path=pet),
                Path(raw) / "case",
                state,
                model_gateway=gateway,
            )
            mri_result = adapter.execute("mri.analyze", [mri_id], {})
            pet_result = adapter.execute("abeta.quantify", [mri_id, pet_id], {})
            registration = adapter.execute("image.register", [pet_id, mri_id], {"moving": pet_id, "fixed": mri_id, "purpose": "contract"})
            assert mri_result["measurements"] and pet_result["measurements"]
            assert registration["registration_qc"]["status"] == "PASS"
            quantitative_calls = [item for item in Handler.calls if item["path"] == "/quantitative"]
            assert len(quantitative_calls) == 3
            assert [item["payload"]["operation"] for item in quantitative_calls] == [
                "MRI_ANALYZE", "ABETA_PET_QUANTIFY", "IMAGE_REGISTER",
            ]
            assert all(str(image) not in json.dumps(item["payload"]) for item in quantitative_calls)
            assert (Path(raw) / "case" / "tool_artifacts" / "remote_quantitative" / quantitative_calls[0]["payload"]["request_id"] / "mri_fastsurfer_stats.csv").is_file()
        routes = [item["path"] for item in Handler.calls if item["method"] == "POST"]
        assert "/planner" in routes and "/knowledge" in routes and "/fusion" in routes
        assert "/files/upload" in routes and "/imaging/batch" in routes and "/quantitative" in routes
        structured_calls = [
            item["payload"]
            for item in Handler.calls
            if item["method"] == "POST" and item["path"] in {"/planner", "/knowledge", "/fusion"}
        ]
        assert structured_calls
        assert all(item["output_policy"] == "STAGE_AWARE" for item in structured_calls)
        assert all("max_tokens" not in item for item in structured_calls)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    config["models"]["base_url"] = f"http://127.0.0.1:{server.server_port}"
    offline = StructuredModelGateway(config, PROJECT_ROOT / "data" / "runtime" / "contract_offline").health()
    assert offline["status"] == "UNAVAILABLE"
    print(json.dumps({"status": "PASS", "kind": "HTTP_CONTRACT_ONLY", "routes": routes, "offline_detection": offline["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
