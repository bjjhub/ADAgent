from __future__ import annotations

import csv
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from src.config_loader import load_project_config
from src.domain import CaseSpec
from src.dynamic_workflow import DEFAULT_VISUAL_REVIEW, execute_case


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeGateway:
    def __init__(self, _config: dict, _trace_root: Path) -> None:
        self.calls = 0
        self.enabled = True

    def generate(self, *, purpose: str, system_prompt: str, payload: dict, schema: dict) -> dict:
        del system_prompt, schema
        self.calls += 1
        if purpose == "PLANNER_STEP":
            if not payload.get("result_index"):
                return {
                    "assessment": "需要先读取已有临床事实。",
                    "open_questions": ["认知与功能资料支持何种临床阶段？"],
                    "decision": "ACT",
                    "actions": [{
                        "tool": "clinical.read",
                        "question": "读取认知和功能字段",
                        "inputs": [],
                        "parameters": {"fields": ["mmse", "global_cdr", "faq_total_score"]},
                        "reason": "这些资料直接影响临床阶段判断",
                    }],
                    "stop_reason": "",
                }
            return {
                "assessment": "临床事实已取得，当前资料内没有更多可执行影像调查。",
                "open_questions": ["缺少影像和病因标志物。"],
                "decision": "FINISH",
                "actions": [],
                "stop_reason": "AVAILABLE_EVIDENCE_EXHAUSTED",
            }
        if purpose == "REFLECTION":
            return {
                "recommendation": "FINISH",
                "reason": "现有资料内没有可改变判断的补查。",
                "unresolved_questions": ["影像与病因标志物未知。"],
                "suggested_actions": [],
            }
        if purpose == "FINAL_DECISION":
            return {
                "final_class": "MCI",
                "clinical_stage": "MCI",
                "etiologic_impression": "缺少病因标志物，AD 病因未知。",
                "biomarker_summary": {"MRI": "UNKNOWN", "ABETA_PET": "UNKNOWN", "FDG_PET": "UNKNOWN"},
                "confidence": "低",
                "key_findings": ["MMSE 24，global CDR 0.5，FAQ 3。"],
                "supporting_results": ["result_001"],
                "conflicting_results": [],
                "diagnostic_reason": "现有认知与功能资料支持受限的 MCI 暂定分类。",
                "limitations": ["缺少 MRI、Aβ-PET 和 FDG-PET。"],
            }
        raise AssertionError(purpose)


class StallGateway(FakeGateway):
    def generate(self, *, purpose: str, system_prompt: str, payload: dict, schema: dict) -> dict:
        del system_prompt, schema
        self.calls += 1
        if purpose == "PLANNER_STEP":
            if not payload.get("result_index"):
                tool = "clinical.read"
                inputs: list[str] = []
                parameters = {"fields": ["mmse", "global_cdr", "faq_total_score"]}
            else:
                tool = "results.read"
                inputs = ["result_001"]
                parameters = {"result_id": "result_001", "fields": ["mmse", "global_cdr", "faq_total_score"]}
            return {
                "assessment": "重复读取不会产生新证据。",
                "open_questions": ["当前资料还能否补充信息？"],
                "decision": "ACT",
                "actions": [{
                    "tool": tool,
                    "question": f"以第 {self.calls} 种措辞读取同一临床字段",
                    "inputs": inputs,
                    "parameters": parameters,
                    "reason": "验证停滞恢复",
                }],
                "stop_reason": "",
            }
        if purpose == "REFLECTION":
            return {
                "recommendation": "CONTINUE",
                "reason": "尝试最后一个可执行方向。",
                "unresolved_questions": ["最后一次核查是否有新增证据？"],
                "suggested_actions": ["读取现有临床字段"],
            }
        if purpose == "FINAL_DECISION":
            return {
                "final_class": "MCI",
                "clinical_stage": "MCI",
                "etiologic_impression": "病因资料不足。",
                "biomarker_summary": {"MRI": "UNKNOWN"},
                "confidence": "低",
                "key_findings": ["实际读取 MMSE、CDR 和 FAQ。"],
                "supporting_results": ["result_001"],
                "conflicting_results": [],
                "diagnostic_reason": "临床字段已成功读取；后续重复读取均复用同一结果，没有形成新增证据。反思给出一次恢复方向后仍无进展，因此按当前资料无法继续取得信息结束，并保留病因不确定性。",
                "limitations": ["缺少影像病因证据。"],
            }
        raise AssertionError(purpose)


class ImagingFinishGateway(FakeGateway):
    hulu_calls: list[dict] = []

    def generate(self, *, purpose: str, system_prompt: str, payload: dict, schema: dict) -> dict:
        if purpose != "FINAL_DECISION":
            return super().generate(purpose=purpose, system_prompt=system_prompt, payload=payload, schema=schema)
        self.calls += 1
        return {
            "final_class": "MCI",
            "clinical_stage": "MCI",
            "etiologic_impression": "影像已视觉复核，但本契约测试未执行定量。",
            "biomarker_summary": {"MRI": "VISUALLY_REVIEWED", "ABETA_PET": "VISUALLY_REVIEWED", "FDG_PET": "VISUALLY_REVIEWED"},
            "confidence": "低",
            "key_findings": ["MMSE 24，且三种影像均已进入 Hulu 视觉复核。"],
            "supporting_results": ["result_001"],
            "conflicting_results": [],
            "diagnostic_reason": "临床资料支持受限暂定判断；本测试只验证最终综合前的影像视觉复核闸口。",
            "limitations": [],
        }

    def run_hulu_batch(self, **request: object) -> dict:
        type(self).hulu_calls.append(dict(request))
        task = request["tasks"][0]
        observations = []
        for item in task["inputs"]:
            regions = [value for value in str(item.get("region") or "WHOLE_IMAGE").split(",") if value]
            observations.extend({
                "artifact_ref": item["artifact_ref"],
                "modality": item["modality"],
                "region": region,
                "laterality": "NOT_APPLICABLE" if region == "IMAGE_QUALITY" else "BILATERAL",
                "assessability": "ASSESSABLE",
                "observation": f"{region} 已逐项观察。",
                "visual_evidence": "输入视图中可直接定位该目标。",
                "confidence": "MODERATE",
                "qc_issues": [],
            } for region in regions)
        return {"results": [{
            "task_id": task["task_id"],
            "status": "completed",
            "parsed_output": {
                "answer": f"已完成 {task['inputs'][0]['modality']} 单模态逐脑区观察。",
                "findings": [f"{task['inputs'][0]['modality']} 的目标脑区均有结构化观察。"],
                "observations": observations,
                "used_inputs": [item["artifact_ref"] for item in task["inputs"]],
                "limitations": [],
            },
            "combination_mode": "SINGLE_IMAGE",
            "input_preprocessing": [],
        }]}


def main() -> int:
    config = deepcopy(load_project_config(PROJECT_ROOT))
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        clinical = root / "clinical.csv"
        with clinical.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case_id", "visit_id", "mmse", "global_cdr", "faq_total_score"])
            writer.writeheader()
            writer.writerow({"case_id": "C001", "visit_id": "V1", "mmse": 24, "global_cdr": 0.5, "faq_total_score": 3})
        case = CaseSpec(
            case_id="C001",
            visit_id="V1",
            clinical_record_path=clinical,
            clinical_selector={"case_id_column": "case_id", "case_id_value": "C001", "visit_id_column": "visit_id", "visit_id_value": "V1"},
        )
        case_dir = root / "case"
        with patch("src.dynamic_workflow.StructuredModelGateway", FakeGateway):
            result = execute_case(PROJECT_ROOT, config, case, case_dir)
        assert result["final_class"] == "MCI"
        assert result["run_status"] == "COMPLETED_WITH_LIMITATIONS"
        assert result["counters"]["tool_calls"] == 1
        required = {"input.json", "state.json", "history.jsonl", "files.json", "result.json", "report.md", "reflection.json"}
        assert all((case_dir / name).is_file() for name in required)
        state = json.loads((case_dir / "state.json").read_text(encoding="utf-8"))
        assert float(state["results"][0]["content"]["facts"]["mmse"]) == 24.0

        stall_dir = root / "stall_case"
        with patch("src.dynamic_workflow.StructuredModelGateway", StallGateway):
            stalled = execute_case(PROJECT_ROOT, config, case, stall_dir)
        assert stalled["stop_reason"] == "NO_ADDITIONAL_EVIDENCE_AFTER_REVIEW"
        assert stalled["counters"]["tool_calls"] == 2
        assert stalled["counters"]["reflection_calls"] == 1
        stalled_state = json.loads((stall_dir / "state.json").read_text(encoding="utf-8"))
        assert len(stalled_state["results"]) == 2
        assert [item["status"] for item in stalled_state["history"]].count("REUSED") == 2
        reused_ids = [item["result_id"] for item in stalled_state["history"] if item["status"] == "REUSED"]
        assert reused_ids == ["result_002", "result_002"]
        assert "DUPLICATE_ACTION" not in json.dumps(stalled_state, ensure_ascii=False)
        report = (stall_dir / "report.md").read_text(encoding="utf-8")
        assert "仍无进展" in report and "result_001" in report

        image_paths = {}
        for modality in ("mri", "abeta", "fdg"):
            image_paths[modality] = root / f"{modality}.nii.gz"
            image_paths[modality].write_bytes(modality.encode("utf-8"))
        imaging_case = CaseSpec(
            case_id="C001",
            visit_id="V1",
            clinical_record_path=clinical,
            clinical_selector={"case_id_column": "case_id", "case_id_value": "C001", "visit_id_column": "visit_id", "visit_id_value": "V1"},
            mri_path=image_paths["mri"],
            abeta_pet_path=image_paths["abeta"],
            fdg_pet_path=image_paths["fdg"],
        )
        imaging_dir = root / "imaging_case"
        ImagingFinishGateway.hulu_calls = []
        with patch("src.dynamic_workflow.StructuredModelGateway", ImagingFinishGateway):
            imaging_result = execute_case(PROJECT_ROOT, config, imaging_case, imaging_dir)
        imaging_state = json.loads((imaging_dir / "state.json").read_text(encoding="utf-8"))
        hulu_results = [item for item in imaging_state["results"] if item["tool"] == "hulu.observe"]
        assert len(hulu_results) == 3 and all(item["status"] == "COMPLETED" for item in hulu_results)
        result_modalities = {
            imaging_state["files"][int(item["inputs"][0].split("_")[1]) - 1]["modality"]
            for item in hulu_results
        }
        assert result_modalities == {"MRI", "ABETA_PET", "FDG_PET"}
        assert all(len(item["inputs"]) == 1 for item in hulu_results)
        assert all(item["content"]["observations"] for item in hulu_results)
        assert imaging_state["history"][-1]["mandatory_visual_review"] is True
        assert len(ImagingFinishGateway.hulu_calls) == 3
        assert all(len(call["tasks"][0]["inputs"]) == 1 for call in ImagingFinishGateway.hulu_calls)
        assert imaging_result["counters"]["tool_calls"] == 4
        assert len(imaging_result["visual_observations"]) == sum(
            len(spec["regions"]) for spec in DEFAULT_VISUAL_REVIEW.values()
        )
        assert {item["modality"] for item in imaging_result["visual_observations"]} == {"MRI", "ABETA_PET", "FDG_PET"}
        imaging_report = (imaging_dir / "report.md").read_text(encoding="utf-8")
        assert "## 影像视觉观察" in imaging_report
        assert all(region in imaging_report for region in ("HIPPOCAMPUS", "POSTERIOR_CINGULATE", "PRECUNEUS"))
    print(json.dumps({"status": "PASS", "kind": "DYNAMIC_LOOP_CONTRACT"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
