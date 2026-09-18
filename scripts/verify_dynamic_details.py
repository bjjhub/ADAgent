from __future__ import annotations

import json
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from src.case_state import CaseState
from src.config_loader import load_project_config
from src.context_builder import build_planner_context, compact_history
from src.domain import CaseSpec
from src.dynamic_tool_adapter import DynamicToolAdapter, _normalize_measurements, _region_matches, _select_measurements
from src.dynamic_workflow import (
    DEFAULT_VISUAL_REVIEW,
    _action_signature,
    _ensure_reference_interpretation,
    _ensure_required_visual_review,
    _execute_action,
    _failed_step_records,
    _final_decision,
    _final_interpretation_constraints,
    _medgemma_explain,
    _normalize_final_references,
    _planner_step,
    _record_reflection_continue,
    _render_report,
    _results_for_model,
    _validate_actions,
    _visual_review_inputs,
    _visual_review_limitations,
    _visual_review_status,
)
from src.errors import ModelError, ToolError
from src.image_views import render_image_view
from src.skill_registry import WorkbenchSkillRegistry, enabled_execution_targets


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RepairGateway:
    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[dict] = []

    def generate(self, **request: object) -> dict:
        self.calls += 1
        self.payloads.append(dict(request["payload"]))
        if self.calls == 1:
            tool, parameters = "missing.tool", {}
        else:
            tool, parameters = "clinical.read", {"fields": ["mmse"]}
        return {
            "assessment": "repair contract",
            "open_questions": ["临床阶段？"],
            "decision": "ACT",
            "actions": [{
                "tool": tool,
                "question": "读取资料",
                "inputs": [],
                "parameters": parameters,
                "reason": "验证动作",
            }],
            "stop_reason": "",
        }


class RetryAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, _tool: str, _inputs: list[str], _parameters: dict) -> dict:
        self.calls += 1
        if self.calls == 1:
            raise ModelError("REMOTE_HTTP_TIMEOUT", "temporary")
        return {"status": "PASS", "facts": {"mmse": 24}}


class QuantitativeGateway:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run_quantitative_case(self, **request: object) -> dict:
        self.calls.append(dict(request))
        inputs = request["modality_paths"]
        profile = request.get("reference_profile")
        return {
            "analysis_run_id": f"RUN_{len(self.calls)}",
            "execution_scope": {
                "requested_operation": request.get("operation"),
                "reference_profile_requested": profile,
            },
            "pipeline": {
                "qc_summary": {"overall_status": "PASS"},
                "warnings": [],
                "extracted_features": {
                    "mri": {"roi_rows": [{"region_name": "Left-Lateral-Ventricle", "volume_mm3": 12000}]},
                    "abeta_pet": {"roi_rows": [{
                        "region_name": "ctx-lh-precuneus", "pet_mean": 2.0,
                        "suvr_value": 1.25,
                    }]} if "ABETA_PET" in inputs else {},
                    "fdg_pet": {},
                    "processing": {
                        "metrics": {"ABETA_PET": {
                            "reference_region_label_ids": [7, 8, 46, 47],
                            "suvr_profile_id": profile,
                        }},
                        "registered_modalities": {"ABETA_PET": {
                            "status": "PASS", "registration_qc": {"status": "PASS"},
                        }},
                    },
                },
            },
            "artifacts": [],
        }


class HuluGateway:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run_hulu_batch(self, **request: object) -> dict:
        self.calls.append(dict(request))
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
        return {
            "results": [{
                "task_id": task["task_id"],
                "status": "completed",
                "parsed_output": {
                    "answer": "已完成多模态视觉复核。",
                    "findings": ["影像可供观察。"],
                    "observations": observations,
                    "used_inputs": [item["artifact_ref"] for item in task["inputs"]],
                    "limitations": [],
                },
                "combination_mode": "MULTI_IMAGE",
                "input_preprocessing": [],
            }],
        }


class FinalRepairGateway:
    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[dict] = []

    def generate(self, **request: object) -> dict:
        self.calls += 1
        self.payloads.append(dict(request["payload"]))
        support = ["MMSE supports MCI"] if self.calls == 1 else ["result_001"]
        return {
            "final_class": "MCI", "clinical_stage": "MCI", "etiologic_impression": "limited",
            "biomarker_summary": {}, "confidence": "low", "key_findings": ["MMSE 24"],
            "supporting_results": support, "conflicting_results": [],
            "diagnostic_reason": "Actual clinical evidence supports a limited provisional result.",
            "limitations": ["Imaging unavailable"],
        }


class FinalRecoveryGateway:
    calls = 0

    def generate(self, **_request: object) -> dict:
        self.calls += 1
        return {
            "final_class": "MCI", "clinical_stage": "MCI", "etiologic_impression": "limited",
            "biomarker_summary": {}, "confidence": "low", "key_findings": ["MMSE 24"],
            "supporting_results": ["result_001"], "conflicting_results": [],
            "diagnostic_reason": "Available evidence supports a provisional classification.",
            "limitations": [],
        }


class FinalStageRepairGateway:
    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[dict] = []

    def generate(self, **request: object) -> dict:
        self.calls += 1
        self.payloads.append(dict(request["payload"]))
        final_class, clinical_stage = (("AD", "MCI") if self.calls == 1 else ("CN", "CN"))
        return {
            "final_class": final_class,
            "clinical_stage": clinical_stage,
            "etiologic_impression": "Biomarker etiology remains indeterminate.",
            "biomarker_summary": {"ABETA_PET": {"status": "INDETERMINATE"}},
            "confidence": "low",
            "key_findings": ["Clinical evidence is the basis for the clinical class."],
            "supporting_results": ["result_001"],
            "conflicting_results": [],
            "diagnostic_reason": "Clinical phenotype and biomarker etiology are reported separately.",
            "limitations": ["No applicable biomarker reference interpretation."],
        }


class MedGemmaContractGateway:
    def __init__(self, status: str, basis: str) -> None:
        self.status = status
        self.basis = basis
        self.payloads: list[dict] = []

    def generate(self, **request: object) -> dict:
        self.payloads.append(dict(request["payload"]))
        result_id = request["payload"]["results"][0]["result_id"]
        return {
            "answer": "The raw measurement is available; applicability is reported separately.",
            "used_results": [result_id],
            "supporting_relations": [f"{result_id} contains a measured value and QC."],
            "conflicting_relations": [],
            "unresolved_questions": ["An applicable external cutoff is not supplied."],
            "reference_interpretations": [{
                "result_id": result_id,
                "status": self.status,
                "basis": self.basis,
                "summary": "No applicable external reference was supplied.",
            }],
        }


def _verify_planner_repairs(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 24})
    registry = WorkbenchSkillRegistry(config)
    catalog = registry.catalog(
        available_modalities={"CLINICAL_RECORD"},
        enabled_targets=enabled_execution_targets(config),
        planner_only=True,
    )
    gateway = RepairGateway()
    decision = _planner_step(
        gateway,
        config,
        {"result_index": [], "files": []},
        state=state,
        registry=registry,
        catalog=catalog,
    )
    assert gateway.calls == 2
    assert gateway.payloads[1]["repair_attempt"] == 1
    assert decision["actions"][0]["tool"] == "clinical.read"


def _verify_transient_retry(config: dict, root: Path) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 24})
    state.counters["tool_calls"] = 1
    adapter = RetryAdapter()
    action = {
        "tool": "clinical.read",
        "question": "读取 MMSE",
        "inputs": [],
        "parameters": {"fields": ["mmse"]},
        "reason": "测试瞬态重试",
    }
    result = _execute_action(
        action,
        action_id="action_001",
        state=state,
        adapter=adapter,
        model=object(),
        config=config,
        case_dir=root,
    )
    assert result["status"] == "COMPLETED"
    assert adapter.calls == 2
    assert state.counters["tool_calls"] == 2
    attempts = json.loads((root / "steps" / "action_001" / "attempts.json").read_text(encoding="utf-8"))
    assert [item["status"] for item in attempts["attempts"]] == ["FAILED", "COMPLETED"]


def _verify_composites(config: dict) -> None:
    raw = [
        {"label_id": 17, "region_name": "Left-Hippocampus", "voxel_count": 10, "volume_mm3": 1000, "qc_status": "PASS"},
        {"label_id": 1001, "region_name": "ctx-lh-entorhinal", "voxel_count": 5, "volume_mm3": 500, "qc_status": "PASS"},
        {"label_id": 7, "region_name": "Left-Cerebellum-White-Matter", "voxel_count": 1, "volume_mm3": 100, "qc_status": "PASS"},
        {"label_id": 8, "region_name": "Left-Cerebellum-Cortex", "voxel_count": 2, "volume_mm3": 200, "qc_status": "PASS"},
        {"label_id": 46, "region_name": "Right-Cerebellum-White-Matter", "voxel_count": 3, "volume_mm3": 300, "qc_status": "PASS"},
        {"label_id": 47, "region_name": "Right-Cerebellum-Cortex", "voxel_count": 4, "volume_mm3": 400, "qc_status": "PASS"},
    ]
    rows = _normalize_measurements(raw, "MRI", config["regions"])
    aggregate = next(row for row in rows if row["region"] == "LEFT_MEDIAL_TEMPORAL" and row["metric"] == "volume_ml")
    assert aggregate["value"] == 1.5
    assert aggregate["aggregation"] == "SUM"
    assert aggregate["component_label_ids"] == [17, 1001]
    cerebellum = next(row for row in rows if row["region"] == "WHOLE_CEREBELLUM" and row["metric"] == "volume_ml")
    assert cerebellum["value"] == 1.0 and cerebellum["voxel_count"] == 10
    intracranial = next(row for row in rows if row["metric"] == "intracranial_volume_ml")
    assert intracranial["value"] == 2.5
    selected, missing = _select_measurements(rows, ["entorhinal_cortex_left"])
    assert any(row["region"] == "LEFT_ENTORHINAL" for row in selected) and not missing
    assert _region_matches("CTX_LH_FUSIFORM", "fusiform_left")
    assert _region_matches("CTX_RH_PRECUNEUS", "right_precuneus")
    assert _region_matches("LEFT_ENTORHINAL", "ctx-lh-entorhinal")
    assert _region_matches("BRAIN_STEM", "brainstem")
    assert _region_matches("3RD_VENTRICLE", "third_ventricle")
    assert _region_matches("LEFT_ACCUMBENS_AREA", "accumbens_left")
    assert _region_matches("LEFT_VENTRALDC", "ventral_dc_left")

    pet_rows = _normalize_measurements([
        {"label_id": 7, "region_name": "Left-Cerebellum-White-Matter", "voxel_count": 1, "pet_mean": 1.0, "suvr_value": 0.5, "qc_status": "PASS"},
        {"label_id": 8, "region_name": "Left-Cerebellum-Cortex", "voxel_count": 2, "pet_mean": 2.0, "suvr_value": 1.0, "qc_status": "PASS"},
        {"label_id": 46, "region_name": "Right-Cerebellum-White-Matter", "voxel_count": 3, "pet_mean": 3.0, "suvr_value": 1.5, "qc_status": "PASS"},
        {"label_id": 47, "region_name": "Right-Cerebellum-Cortex", "voxel_count": 4, "pet_mean": 2.0, "suvr_value": 1.0, "qc_status": "PASS"},
    ], "ABETA_PET", config["regions"])
    whole_reference = [row for row in pet_rows if row["region"] == "WHOLE_CEREBELLUM"]
    assert next(row for row in whole_reference if row["metric"] == "mean_value")["value"] == 2.2
    assert next(row for row in whole_reference if row["metric"] == "suvr_value")["value"] == 1.1


def _verify_full_table_retrieval(config: dict, root: Path) -> None:
    state = CaseState(case="C001", visit=None, clinical={})
    rows = [
        {"region": "LEFT_HIPPOCAMPUS", "metric": "volume_ml", "value": 2.4, "unit": "mL"},
        {"region": "RIGHT_HIPPOCAMPUS", "metric": "volume_ml", "value": 2.9, "unit": "mL"},
        {"region": "RIGHT_LATERAL_VENTRICLE", "metric": "volume_ml", "value": 27.9, "unit": "mL"},
    ]
    state.add_result(
        tool="mri.analyze",
        question="左侧体积",
        inputs=[],
        content={
            "modality": "MRI", "measurements": rows[:1], "all_measurements": rows,
            "reference_region": [7, 8, 46, 47], "reference_mean": None, "suvr_profile_id": "PROFILE_A",
            "qc": {"overall_status": "PASS"},
        },
        status="COMPLETED",
    )
    adapter = DynamicToolAdapter(PROJECT_ROOT, config, CaseSpec(case_id="C001"), root, state)
    read = adapter.execute("results.read", [], {"result_id": "result_001", "regions": ["RIGHT_HIPPOCAMPUS"]})
    assert [row["region"] for row in read["measurements"]] == ["RIGHT_HIPPOCAMPUS"]
    bilateral = adapter.execute("results.read", [], {"result_id": "result_001", "regions": ["hippocampus"]})
    assert [row["region"] for row in bilateral["measurements"]] == ["LEFT_HIPPOCAMPUS", "RIGHT_HIPPOCAMPUS"]
    assert bilateral["missing_regions"] == []
    metric_read = adapter.execute("results.read", [], {
        "result_id": "result_001", "regions": ["RIGHT_HIPPOCAMPUS"], "fields": ["volume_ml"],
    })
    assert metric_read["measurements"] == [rows[1]]
    assert metric_read["reference_region"] == [7, 8, 46, 47]
    assert metric_read["suvr_profile_id"] == "PROFILE_A"
    assert metric_read["qc"]["overall_status"] == "PASS"
    ventricle = adapter.execute("results.read", [], {
        "result_id": "result_001", "regions": ["RIGHT_LATERAL_VENTRICLE"], "fields": ["volume_ml"],
    })
    assert ventricle["measurements"] == [rows[2]]
    assert ventricle["measurements"][0]["unit"] == "mL"
    missing_metric = adapter.execute("results.read", [], {
        "result_id": "result_001", "regions": ["RIGHT_HIPPOCAMPUS"], "fields": ["cortical_thickness_mm"],
    })
    assert missing_metric["status"] == "NOT_AVAILABLE"
    assert missing_metric["missing_fields"] == ["cortical_thickness_mm"]
    missing_reference = adapter.execute("results.read", [], {
        "result_id": "result_001", "fields": ["reference_mean"],
    })
    assert missing_reference["status"] == "NOT_AVAILABLE"
    assert missing_reference["missing_fields"] == ["reference_mean"]
    compared = adapter.execute("roi.compare", [], {
        "result_id": "result_001",
        "regions": ["LEFT_HIPPOCAMPUS", "RIGHT_HIPPOCAMPUS"],
        "metric": "volume_ml",
        "comparison": "DIFFERENCE",
    })
    assert abs(compared["value"] + 0.5) < 1e-9
    state.add_result(
        tool="mri.analyze", question="failed source", inputs=[],
        content={"error_code": "REMOTE_TIMEOUT", "message": "failed"}, status="FAILED",
    )
    failed_read = adapter.execute("results.read", [], {"result_id": "result_002"})
    assert failed_read["status"] == "FAILED"
    assert failed_read["error_code"] == "REMOTE_TIMEOUT"
    state.add_result(
        tool="clinical.read", question="clinical", inputs=[],
        content={"status": "PASS", "facts": {"mmse": 24, "sex": "F"}}, status="COMPLETED",
    )
    clinical_read = adapter.execute("results.read", [], {"result_id": "result_003", "fields": ["mmse"]})
    assert clinical_read["status"] == "PASS" and clinical_read["facts"] == {"mmse": 24}
    absent_clinical = adapter.execute("results.read", [], {"result_id": "result_003", "fields": ["moca"]})
    assert absent_clinical["status"] == "NOT_AVAILABLE" and absent_clinical["missing_fields"] == ["moca"]


def _verify_final_reference_adaptation() -> None:
    value = {
        "supporting_results": ["result_001", "Aβ-PET supports the impression"],
        "conflicting_results": ["No age-matched reference"],
        "key_findings": ["Existing finding"],
        "limitations": [],
    }
    _normalize_final_references(value, {"result_001"})
    assert value["supporting_results"] == ["result_001"]
    assert value["conflicting_results"] == []
    assert value["key_findings"] == ["Existing finding", "Aβ-PET supports the impression"]
    assert value["limitations"] == ["No age-matched reference"]

    invalid = {**value, "supporting_results": ["result_999"]}
    try:
        _normalize_final_references(invalid, {"result_001"})
    except ToolError as exc:
        assert exc.code == "FINAL_RESULT_REFERENCE_INVALID"
        assert "result_001" in str(exc)
    else:
        raise AssertionError("invalid final reference was accepted")

    description_only = {
        "supporting_results": ["Aβ-PET supports the impression"],
        "conflicting_results": [],
        "key_findings": [],
        "limitations": [],
    }
    try:
        _normalize_final_references(description_only, {"result_001"})
    except ToolError as exc:
        assert exc.code == "FINAL_SUPPORTING_RESULT_REQUIRED"
        assert "result_001" in str(exc)
    else:
        raise AssertionError("empty normalized supporting references were accepted")


def _verify_question_sensitive_signatures() -> None:
    base = {"inputs": ["image_001"], "parameters": {"regions": ["HIPPOCAMPUS"]}}
    hulu_a = {"tool": "hulu.observe", "question": "左侧是否萎缩？", **base}
    hulu_b = {"tool": "hulu.observe", "question": "是否存在运动伪影？", **base}
    assert _action_signature(hulu_a) != _action_signature(hulu_b)
    med_a = {"tool": "medgemma.explain", "question": "该数值通常如何解释？", "inputs": ["result_001"], "parameters": {"result_ids": ["result_001"]}}
    med_b = {**med_a, "question": "该参考条件是否适用？"}
    assert _action_signature(med_a) != _action_signature(med_b)
    read_a = {"tool": "results.read", "question": "读取右侧", "inputs": ["result_001"], "parameters": {"result_id": "result_001", "regions": ["RIGHT_HIPPOCAMPUS"], "fields": ["volume_ml"]}}
    read_b = {**read_a, "question": "换一种问法读取右侧"}
    assert _action_signature(read_a) == _action_signature(read_b)


def _verify_mandatory_visual_review(config: dict, root: Path) -> None:
    assert (
        config["models"]["output_policy"]["stage_max_output_tokens"]["HULU_OBSERVATION"]
        == config["remote_runtime"]["hulu"]["output_limit_tokens"]
    ), "Hulu client and deployed worker output limits must remain aligned"
    assert all(
        "IMAGE_QUALITY" not in spec["regions"]
        for spec in DEFAULT_VISUAL_REVIEW.values()
    ), "image quality belongs in qc_issues/limitations, not strict anatomical coverage"
    assert all(len(spec["regions"]) <= 4 for spec in DEFAULT_VISUAL_REVIEW.values())
    state = CaseState(case="C001", visit=None, clinical={})
    source_ids: dict[str, str] = {}
    for modality in ("MRI", "ABETA_PET", "FDG_PET"):
        path = root / f"visual_{modality.lower()}.nii.gz"
        path.write_bytes(modality.encode("utf-8"))
        source_ids[modality] = state.add_file(
            path, modality=modality, source_kind="ORIGINAL", purpose=f"原始 {modality} 影像",
        )
    registry = WorkbenchSkillRegistry(config)
    catalog = registry.catalog(
        available_modalities={"MRI", "ABETA_PET", "FDG_PET"},
        enabled_targets={"LOCAL_HANDLER", "HULU"},
        planner_only=True,
    )
    pending = _visual_review_status(state, catalog)
    assert pending["status"] == "WAITING_FOR_ANALYSIS"
    assert pending["pending_modalities"] == []
    assert pending["waiting_for_analysis_modalities"] == ["ABETA_PET", "FDG_PET", "MRI"]
    selected = _visual_review_inputs(state, pending["available_modalities"])
    assert set(selected) == set(source_ids.values())
    assert {state.file(ref)["modality"] for ref in selected} == {"MRI", "ABETA_PET", "FDG_PET"}
    mri_slices = root / "mri_slices.png"
    mri_chart = root / "mri_chart.png"
    mri_slices.write_bytes(b"slices")
    mri_chart.write_bytes(b"chart")
    mri_slices_id = state.add_file(
        mri_slices, modality="MRI", source_kind="DERIVED", purpose="slices", parent_ids=[source_ids["MRI"]],
    )
    state.add_file(
        mri_chart, modality="MRI", source_kind="DERIVED", purpose="roi_chart", parent_ids=[source_ids["MRI"]],
    )
    assert _visual_review_inputs(state, ["MRI"]) == [mri_slices_id]
    abeta_suvr = root / "abeta_suvr_map.nii.gz"
    abeta_suvr.write_bytes(b"suvr")
    abeta_suvr_id = state.add_file(
        abeta_suvr, modality="ABETA_PET", source_kind="DERIVED", purpose="abeta_pet_suvr_map",
        parent_ids=[source_ids["ABETA_PET"]],
    )
    assert _visual_review_inputs(state, ["ABETA_PET"]) == [abeta_suvr_id]
    normalized_hulu = _validate_actions([{
        "tool": "hulu.observe",
        "question": "复核 Aβ 摄取分布",
        "inputs": [source_ids["ABETA_PET"]],
        "parameters": {"regions": ["LEFT_HIPPOCAMPUS"], "target_laterality": "LEFT"},
        "reason": "test preferred visual input",
    }], state=state, registry=registry, catalog=catalog, limit=1)
    assert normalized_hulu[0]["inputs"] == [abeta_suvr_id]
    for modality, tool in (("MRI", "mri.analyze"), ("ABETA_PET", "abeta.quantify"), ("FDG_PET", "fdg.quantify")):
        state.add_result(
            tool=tool, question="quantify", inputs=[source_ids[modality]], status="COMPLETED",
            content={"measurements": [{"region": "WHOLE_BRAIN", "metric": "value", "value": 1}]},
        )
    ready = _visual_review_status(state, catalog)
    assert ready["status"] == "PENDING"
    assert ready["pending_modalities"] == ["ABETA_PET", "FDG_PET", "MRI"]

    gateway = HuluGateway()
    results = []
    while True:
        result = _ensure_required_visual_review(
            state=state,
            registry=registry,
            catalog=catalog,
            adapter=object(),
            model=gateway,
            config=config,
            case_dir=root,
            round_number=3,
            max_calls=24,
        )
        if result is None:
            break
        results.append(result)
    assert len(results) == 3 and all(item["status"] == "COMPLETED" for item in results)
    assert state.counters["tool_calls"] == 3
    assert state.history[-1]["mandatory_visual_review"] is True
    assert _visual_review_status(state, catalog)["status"] == "COMPLETED"
    assert _visual_review_limitations(state) == []
    assert _ensure_required_visual_review(
        state=state, registry=registry, catalog=catalog, adapter=object(), model=gateway,
        config=config, case_dir=root, round_number=3, max_calls=24,
    ) is None
    assert len(gateway.calls) == 3
    task_modalities = [call["tasks"][0]["inputs"][0]["modality"] for call in gateway.calls]
    assert task_modalities == ["ABETA_PET", "FDG_PET", "MRI"]
    assert all(len(call["tasks"][0]["inputs"]) == 1 for call in gateway.calls)
    assert all(call["tasks"][0]["inputs"][0]["display"]["target_laterality"] == "BILATERAL" for call in gateway.calls)

    try:
        _validate_actions([{
            "tool": "hulu.observe",
            "question": "不要把 MRI 和 PET 塞进同一次泛化观察",
            "inputs": [source_ids["MRI"], source_ids["ABETA_PET"]],
            "parameters": {"regions": ["HIPPOCAMPUS"], "target_laterality": "BILATERAL"},
            "reason": "验证单模态边界",
        }], state=state, registry=registry, catalog=catalog, limit=1)
    except ToolError as exc:
        assert exc.code == "HULU_MODALITY_SCOPE_INVALID"
    else:
        raise AssertionError("multi-modality Hulu request was accepted")

    failed_state = CaseState(case="C002", visit=None, clinical={})
    failed_path = root / "failed_visual_mri.nii.gz"
    failed_path.write_bytes(b"mri")
    failed_id = failed_state.add_file(failed_path, modality="MRI", source_kind="ORIGINAL", purpose="MRI")
    failed_state.add_result(
        tool="hulu.observe", question="review", inputs=[failed_id], status="FAILED",
        content={"error_code": "HULU_BATCH_TIMEOUT", "message": "timeout"},
    )
    assert "已尝试但未成功" in _visual_review_limitations(failed_state)[0]

    generic_state = CaseState(case="C003", visit=None, clinical={})
    generic_id = generic_state.add_file(failed_path, modality="MRI", source_kind="ORIGINAL", purpose="MRI")
    generic_state.add_result(
        tool="hulu.observe", question="review", inputs=[generic_id], status="COMPLETED",
        content={
            "answer": "MRI存在萎缩。", "findings": ["存在萎缩"], "used_inputs": [generic_id],
            "limitations": [], "target_regions": ["HIPPOCAMPUS"],
        },
    )
    generic_status = _visual_review_status(generic_state, catalog)
    assert generic_status["status"] == "ATTEMPTED_WITH_FAILURE"
    assert generic_status["completed_modalities"] == []


def _verify_quantitative_inputs_and_profiles(config: dict, root: Path) -> None:
    mri, pet_a, pet_b = root / "mri.nii.gz", root / "pet_a.nii.gz", root / "pet_b.nii.gz"
    for path in (mri, pet_a, pet_b):
        path.write_bytes(b"input")
    state = CaseState(case="C001", visit=None, clinical={})
    mri_id = state.add_file(mri, modality="MRI", source_kind="ORIGINAL", purpose="MRI")
    pet_a_id = state.add_file(pet_a, modality="ABETA_PET", source_kind="ORIGINAL", purpose="ABETA A")
    pet_b_id = state.add_file(pet_b, modality="ABETA_PET", source_kind="ORIGINAL", purpose="ABETA B")
    gateway = QuantitativeGateway()
    adapter = DynamicToolAdapter(
        PROJECT_ROOT, config, CaseSpec(case_id="C001"), root, state, model_gateway=gateway,
    )
    parameters = {"regions": ["CTX_LH_PRECUNEUS"], "reference_profile": "PROFILE_A"}
    first = adapter.execute("abeta.quantify", [mri_id, pet_a_id], parameters)
    repeated = adapter.execute("abeta.quantify", [mri_id, pet_a_id], parameters)
    assert len(gateway.calls) == 1
    assert first["measurements"] == repeated["measurements"]
    assert first["reference_mean"] == 1.6
    assert gateway.calls[0]["modality_paths"] == {"MRI": mri.resolve(), "ABETA_PET": pet_a.resolve()}
    assert gateway.calls[0]["reference_profile"] == "PROFILE_A"
    adapter.execute("abeta.quantify", [mri_id, pet_a_id], {**parameters, "reference_profile": "PROFILE_B"})
    adapter.execute("abeta.quantify", [mri_id, pet_b_id], parameters)
    assert len(gateway.calls) == 3
    registration = adapter.execute("image.register", [pet_b_id, mri_id], {
        "moving": pet_b_id, "fixed": mri_id, "purpose": "verify exact inputs",
    })
    assert gateway.calls[-1]["operation"] == "IMAGE_REGISTER"
    assert gateway.calls[-1]["modality_paths"]["ABETA_PET"] == pet_b.resolve()
    assert registration["moving"] == pet_b_id and registration["fixed"] == mri_id


def _verify_round_context(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={})
    for index in range(1, 8):
        region = "LEFT_LATERAL_VENTRICLE" if index == 1 else f"REGION_{index}"
        result = state.add_result(
            tool="mri.analyze", question=f"result {index}", inputs=[], status="COMPLETED",
            content={
                "modality": "MRI",
                "measurements": [{"region": region, "metric": "volume_ml", "value": index, "unit": "mL"}],
                "all_measurements": [{"region": region, "metric": "volume_ml", "value": index, "unit": "mL"}],
                "available_regions": [region], "qc": {"overall_status": "PASS"},
            },
        )
        state.history.append({"round": index, "tool": "mri.analyze", "status": "COMPLETED", "result_id": result["result_id"]})
        if index == 5:
            state.history.append({"round": index, "decision": "REFLECTION_CONTINUE", "status": "COMPLETED", "reason": "new direction"})
    state.open_questions = ["需要核查脑室体积"]
    compact_history(state, recent_full_rounds=3)
    context = build_planner_context(
        state, background={}, available_tools=[], workflow=config["workflow"], context_config={"recent_full_rounds": 3},
    )
    assert {item["round"] for item in context["recent_history"]} == {5, 6, 7}
    assert len(context["recent_history"]) == 4
    assert "result_001" in state.history_summary and "LEFT_LATERAL_VENTRICLE" in state.history_summary
    assert any(item["result_id"] == "result_001" for item in context["relevant_previous_results"])
    assert len(context["relevant_previous_results"]) < 5


def _verify_final_reference_repair(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 24})
    state.add_result(
        tool="clinical.read", question="clinical", inputs=[], status="COMPLETED",
        content={"status": "PASS", "facts": {"mmse": 24}},
    )
    gateway = FinalRepairGateway()
    final = _final_decision(
        gateway, config, state, {"missing_modalities": ["MRI"]},
        "NO_FURTHER_ACTIONABLE_INFORMATION", time.monotonic(),
    )
    assert gateway.calls == 2
    assert gateway.payloads[1]["previous_output_error"]["code"] == "FINAL_SUPPORTING_RESULT_REQUIRED"
    assert "result_001" in gateway.payloads[1]["previous_output_error"]["message"]
    assert final["supporting_results"] == ["result_001"]


def _verify_reference_interpretation_contract(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"age_at_visit": 81, "sex": "F"})
    quantified = state.add_result(
        tool="abeta.quantify", question="quantify", inputs=["image_001"], status="COMPLETED",
        content={
            "status": "PASS", "modality": "ABETA_PET",
            "measurements": [{"region": "PRECUNEUS", "metric": "suvr_value", "value": 1.2, "unit": "ratio"}],
            "suvr_profile_id": "ABETA_WHOLE_CEREBELLUM_SUVR_V1",
            "suvr_profile_ids": ["ABETA_WHOLE_CEREBELLUM_SUVR_V1"],
            "normative_profile_ids": [],
        },
    )
    action = {
        "question": "Explain reference applicability.",
        "parameters": {"result_ids": [quantified["result_id"]]},
    }
    explanation = _medgemma_explain(
        MedGemmaContractGateway("UNAVAILABLE", "NONE"), config, state, action,
    )
    state.add_result(
        tool="medgemma.explain", question=action["question"], inputs=[quantified["result_id"]],
        status="COMPLETED", content=explanation,
    )
    constraints = _final_interpretation_constraints(state)
    abeta = constraints["modalities"]["ABETA_PET"]
    assert abeta["reference_interpretation_status"] == "UNAVAILABLE"
    assert abeta["processing_reference_profile_ids"] == ["ABETA_WHOLE_CEREBELLUM_SUVR_V1"]
    assert abeta["medgemma_reference_interpretations"][0]["status"] == "UNAVAILABLE"

    partial = _medgemma_explain(
        MedGemmaContractGateway("PARTIAL", "MODEL_KNOWLEDGE"), config, state, action,
    )
    state.add_result(
        tool="medgemma.explain", question="general knowledge", inputs=[quantified["result_id"]],
        status="COMPLETED", content=partial,
    )
    assert (
        _final_interpretation_constraints(state)["modalities"]["ABETA_PET"]["reference_interpretation_status"]
        == "PARTIAL"
    )

    quantified["content"]["normative_profile_ids"] = ["AGE_MATCHED_PROFILE"]
    assert (
        _final_interpretation_constraints(state)["modalities"]["ABETA_PET"]["reference_interpretation_status"]
        == "AVAILABLE"
    )


def _verify_required_reference_interpretation(config: dict, root: Path) -> None:
    state = CaseState(case="C001", visit=None, clinical={"age_at_visit": 81, "sex": "F"})
    quantified = state.add_result(
        tool="abeta.quantify", question="quantify", inputs=["image_001"], status="COMPLETED",
        content={
            "status": "PASS", "modality": "ABETA_PET",
            "measurements": [{"region": "PRECUNEUS", "metric": "suvr_value", "value": 1.2, "unit": "ratio"}],
            "suvr_profile_id": "ABETA_WHOLE_CEREBELLUM_SUVR_V1",
            "normative_profile_ids": [],
        },
    )
    registry = WorkbenchSkillRegistry(config)
    catalog = [{"tool": "medgemma.explain", "availability": "READY"}]
    gateway = MedGemmaContractGateway("PARTIAL", "MODEL_KNOWLEDGE")
    case_dir = root / "required_reference"
    (case_dir / "steps").mkdir(parents=True)
    result = _ensure_reference_interpretation(
        state=state,
        registry=registry,
        catalog=catalog,
        adapter=object(),
        model=gateway,
        config=config,
        case_dir=case_dir,
        round_number=3,
        max_calls=24,
    )
    assert result is not None and result["tool"] == "medgemma.explain"
    assert state.counters["tool_calls"] == 1
    assert gateway.payloads[0]["reference_query"] == {
        "age_at_visit": 81,
        "sex": "F",
        "targets": [{
            "result_id": quantified["result_id"],
            "modality": "ABETA_PET",
            "regions": ["PRECUNEUS"],
            "metrics": ["suvr_value"],
        }],
    }
    assert _ensure_reference_interpretation(
        state=state,
        registry=registry,
        catalog=catalog,
        adapter=object(),
        model=gateway,
        config=config,
        case_dir=case_dir,
        round_number=4,
        max_calls=24,
    ) is None


def _verify_clinical_class_contract(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 29, "global_cdr": 0, "faq_total_score": 0})
    state.assessment = "Stale planner text that predates the latest result."
    state.open_questions = ["A question already resolved by the latest result."]
    state.add_result(
        tool="clinical.read", question="clinical", inputs=[], status="COMPLETED",
        content={"status": "PASS", "facts": dict(state.clinical)},
    )
    gateway = FinalStageRepairGateway()
    final = _final_decision(
        gateway, config, state, {"missing_modalities": []},
        "AVAILABLE_EVIDENCE_EXHAUSTED", time.monotonic(),
    )
    assert gateway.calls == 2
    assert gateway.payloads[1]["previous_output_error"]["code"] == "FINAL_CLINICAL_CLASS_MISMATCH"
    assert "assessment" not in gateway.payloads[0] and "open_questions" not in gateway.payloads[0]
    assert "interpretation_constraints" in gateway.payloads[0]
    assert final["final_class"] == final["clinical_stage"] == "CN"


def _verify_failed_step_recovery(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 24})
    state.add_result(
        tool="clinical.read", question="baseline", inputs=[], status="COMPLETED",
        content={"status": "PASS", "facts": {"mmse": 24}},
    )
    failed = state.add_result(
        tool="mri.analyze", question="measure MRI", inputs=["image_001"], status="FAILED",
        content={"error_code": "REMOTE_HTTP_TIMEOUT", "message": "temporary timeout"},
    )
    recovered = state.add_result(
        tool="mri.analyze", question="measure MRI", inputs=["image_001"], status="COMPLETED",
        content={"status": "PASS", "measurements": [
            {"region": "LEFT_HIPPOCAMPUS", "metric": "volume_ml", "value": 2.4, "unit": "mL"},
        ]},
    )
    action = {
        "tool": "mri.analyze", "question": "measure MRI", "inputs": ["image_001"],
        "parameters": {"regions": ["LEFT_HIPPOCAMPUS"]}, "reason": "quantify",
    }
    state.history.extend([
        {**action, "round": 1, "status": "FAILED", "result_id": failed["result_id"]},
        {**action, "round": 2, "status": "COMPLETED", "result_id": recovered["result_id"]},
    ])
    records = _failed_step_records(state)
    assert records == [{
        "result_id": "result_002", "tool": "mri.analyze", "code": "REMOTE_HTTP_TIMEOUT",
        "message": "temporary timeout", "recovery_status": "RECOVERED",
        "recovered_by_result_id": "result_003",
    }]
    final = _final_decision(
        FinalRecoveryGateway(), config, state, {"missing_modalities": []},
        "EVIDENCE_SUFFICIENT", time.monotonic(),
    )
    assert final["run_status"] == "COMPLETED"
    report = _render_report(final)
    assert "已由 result_003 成功恢复" in report
    assert "调用未成功" not in report

    unresolved = state.add_result(
        tool="hulu.observe", question="inspect view", inputs=["image_001"], status="FAILED",
        content={"error_code": "HULU_BATCH_TIMEOUT", "message": "worker timeout"},
    )
    state.history.append({
        "round": 3, "tool": "hulu.observe", "question": "inspect view", "inputs": ["image_001"],
        "parameters": {"regions": ["LEFT_HIPPOCAMPUS"]}, "reason": "inspect",
        "status": "FAILED", "result_id": unresolved["result_id"],
    })
    unresolved_records = _failed_step_records(state)
    assert unresolved_records[-1]["recovery_status"] == "UNRESOLVED"


def _verify_reflection_history(root: Path) -> None:
    state = CaseState(case="C001", visit=None, clinical={})
    reflection = {
        "reason": "Need a different action",
        "unresolved_questions": ["Inspect images"],
        "suggested_actions": ["Use hulu.observe"],
    }
    _record_reflection_continue(state, root, 3, reflection)
    assert state.open_questions == ["Inspect images"]
    assert state.history[-1]["suggested_actions"] == ["Use hulu.observe"]
    assert json.loads((root / "state.json").read_text(encoding="utf-8"))["history"][-1]["decision"] == "REFLECTION_CONTINUE"


def _verify_planner_reference_adaptation(config: dict) -> None:
    state = CaseState(case="C001", visit=None, clinical={"mmse": 24})
    rows = [
        {"region": "LEFT_HIPPOCAMPUS", "metric": "volume_ml", "value": 2.4, "unit": "mL"},
        {"region": "RIGHT_HIPPOCAMPUS", "metric": "volume_ml", "value": 2.9, "unit": "mL"},
    ]
    state.add_result(
        tool="mri.analyze",
        question="MRI",
        inputs=["image_001"],
        content={"measurements": [], "all_measurements": rows},
        status="COMPLETED",
    )
    registry = WorkbenchSkillRegistry(config)
    catalog = registry.catalog(
        available_modalities={"CLINICAL_RECORD", "MRI"},
        enabled_targets=enabled_execution_targets(config),
        planner_only=True,
    )
    actions = _validate_actions([
        {
            "tool": "clinical.read",
            "question": "读取临床资料",
            "inputs": ["clinical"],
            "parameters": {"fields": ["mmse"]},
            "reason": "验证兼容输入",
        },
        {
            "tool": "results.read",
            "question": "读取 MRI 结果",
            "inputs": ["result_001"],
            "parameters": {"regions": ["LEFT_HIPPOCAMPUS"]},
            "reason": "验证唯一结果引用",
        },
    ], state=state, registry=registry, catalog=catalog, limit=2)
    assert actions[0]["inputs"] == []
    assert actions[1]["inputs"] == ["result_001"]
    assert actions[1]["parameters"]["result_id"] == "result_001"
    summary = _results_for_model(state.results)[0]["content"]
    assert summary["available_regions"] == ["LEFT_HIPPOCAMPUS", "RIGHT_HIPPOCAMPUS"]
    try:
        _validate_actions([{
            "tool": "results.read",
            "question": "含糊引用",
            "inputs": [],
            "parameters": {"regions": []},
            "reason": "必须失败",
        }], state=state, registry=registry, catalog=catalog, limit=2)
    except ToolError as exc:
        assert exc.code == "PLANNER_PARAMETERS_INVALID"
    else:
        raise AssertionError("ambiguous results.read reference was accepted")


def _verify_pet_input_completion(config: dict, root: Path) -> None:
    state = CaseState(case="C001", visit=None, clinical={})
    mri = root / "pet_input_mri.nii.gz"
    pet = root / "pet_input_abeta.nii.gz"
    mri.write_bytes(b"mri")
    pet.write_bytes(b"pet")
    mri_id = state.add_file(mri, modality="MRI", source_kind="ORIGINAL", purpose="MRI")
    pet_id = state.add_file(pet, modality="ABETA_PET", source_kind="ORIGINAL", purpose="Aβ-PET")
    registry = WorkbenchSkillRegistry(config)
    catalog = registry.catalog(
        available_modalities={"MRI", "ABETA_PET"},
        enabled_targets=enabled_execution_targets(config),
        planner_only=True,
    )
    mri_action = _validate_actions([{
        "tool": "mri.analyze",
        "question": "分析唯一 MRI",
        "inputs": [],
        "parameters": {"regions": [], "force_rerun": False},
        "reason": "验证唯一 MRI 自动补齐",
    }], state=state, registry=registry, catalog=catalog, limit=2)
    assert mri_action[0]["inputs"] == [mri_id]

    empty_pet_action = _validate_actions([{
        "tool": "abeta.quantify",
        "question": "定量唯一 Aβ-PET",
        "inputs": [],
        "parameters": {"regions": [], "reference_profile": None, "force_rerun": False},
        "reason": "验证唯一 MRI 和 PET 自动补齐",
    }], state=state, registry=registry, catalog=catalog, limit=2)
    assert empty_pet_action[0]["inputs"] == [mri_id, pet_id]

    actions = _validate_actions([{
        "tool": "abeta.quantify",
        "question": "读取 Aβ-PET",
        "inputs": [pet_id],
        "parameters": {"regions": [], "reference_profile": None},
        "reason": "验证唯一 MRI 自动补齐",
    }], state=state, registry=registry, catalog=catalog, limit=2)
    assert actions[0]["inputs"] == [mri_id, pet_id]

    derived_mri = root / "pet_input_mri_derived.nii.gz"
    derived_mri.write_bytes(b"derived")
    state.add_file(derived_mri, modality="MRI", source_kind="DERIVED", purpose="segmentation")
    actions = _validate_actions([{
        "tool": "abeta.quantify",
        "question": "读取 Aβ-PET",
        "inputs": [pet_id],
        "parameters": {"regions": [], "reference_profile": None},
        "reason": "派生 MRI 不应阻止使用原始 MRI",
    }], state=state, registry=registry, catalog=catalog, limit=2)
    assert actions[0]["inputs"] == [mri_id, pet_id]

    second_mri = root / "pet_input_mri_2.nii.gz"
    second_mri.write_bytes(b"mri2")
    state.add_file(second_mri, modality="MRI", source_kind="ORIGINAL", purpose="MRI 2")
    try:
        _validate_actions([{
            "tool": "abeta.quantify",
            "question": "读取 Aβ-PET",
            "inputs": [pet_id],
            "parameters": {"regions": [], "reference_profile": None},
            "reason": "多 MRI 不应猜测",
        }], state=state, registry=registry, catalog=catalog, limit=2)
    except ToolError as exc:
        assert exc.code == "PET_QUANTIFY_INPUT_INVALID"
    else:
        raise AssertionError("ambiguous MRI companion input was accepted")


def _verify_roi_views(root: Path) -> None:
    shape = (24, 26, 28)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    labels = np.zeros(shape, dtype=np.int16)
    labels[5:10, 7:13, 9:16] = 17
    labels[14:19, 12:18, 10:17] = 53
    base_path, label_path = root / "base.nii.gz", root / "labels.nii.gz"
    nib.save(nib.Nifti1Image(base, np.eye(4)), base_path)
    nib.save(nib.Nifti1Image(labels, np.eye(4)), label_path)
    rows = [
        {"region": "LEFT_HIPPOCAMPUS", "label_id": 17, "metric": "volume_ml", "value": 2.4, "unit": "mL"},
        {"region": "RIGHT_HIPPOCAMPUS", "label_id": 53, "metric": "volume_ml", "value": 2.9, "unit": "mL"},
    ]
    requests = [
        ("roi_crop", [base_path, label_path], {"regions": ["LEFT_HIPPOCAMPUS"]}),
        ("roi_value_map", [base_path, label_path], {"metric": "volume_ml"}),
        ("roi_chart", [], {"metric": "volume_ml"}),
    ]
    for index, (mode, paths, parameters) in enumerate(requests, start=1):
        output = root / f"{mode}.png"
        rendered = render_image_view(
            mode=mode,
            image_paths=paths,
            output_path=output,
            parameters=parameters,
            result_rows=rows,
        )
        with Image.open(output) as image:
            extrema = image.convert("RGB").getextrema()
            assert image.size[0] > 0 and image.size[1] > 0
            assert any(low != high for low, high in extrema), (index, mode, extrema)
        if paths:
            assert rendered["display"]["sources"][0]["axis_codes"] == ["R", "A", "S"]

    pet_path = root / "pet.nii.gz"
    nib.save(nib.Nifti1Image(np.linspace(0, 4, np.prod(shape), dtype=np.float32).reshape(shape), np.eye(4)), pet_path)
    suvr = render_image_view(
        mode="suvr_map", image_paths=[pet_path], output_path=root / "suvr.png",
        parameters={"reference_mean": 2.0, "reference_region": [7, 8, 46, 47]}, result_rows=[],
    )
    assert suvr["display"]["reference_mean"] == 2.0
    assert suvr["display"]["color_scale"]["minimum"] == 0.0
    assert suvr["display"]["color_scale"]["maximum"] >= 2.0


def main() -> int:
    config = deepcopy(load_project_config(PROJECT_ROOT))
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        _verify_planner_repairs(config)
        _verify_transient_retry(config, root)
        _verify_composites(config)
        _verify_full_table_retrieval(config, root)
        _verify_final_reference_adaptation()
        _verify_question_sensitive_signatures()
        _verify_mandatory_visual_review(config, root)
        _verify_quantitative_inputs_and_profiles(config, root)
        _verify_round_context(config)
        _verify_final_reference_repair(config)
        _verify_reference_interpretation_contract(config)
        _verify_required_reference_interpretation(config, root)
        _verify_clinical_class_contract(config)
        _verify_failed_step_recovery(config)
        _verify_reflection_history(root)
        _verify_planner_reference_adaptation(config)
        _verify_pet_input_completion(config, root)
        _verify_roi_views(root)
    print(json.dumps({"status": "PASS", "kind": "DYNAMIC_DETAIL_CONTRACTS"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
