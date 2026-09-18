from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from src.case_state import CaseState
from src.config_loader import redacted_snapshot
from src.context_builder import build_planner_context, compact_history
from src.domain import CaseSpec
from src.dynamic_tool_adapter import DynamicToolAdapter
from src.errors import InputError, ModelError, ToolError
from src.input_loader import resolve_imaging_path, select_clinical_record
from src.io_utils import write_json
from src.model_gateway import StructuredModelGateway
from src.skill_registry import WorkbenchSkillRegistry, enabled_execution_targets


IMAGING_MODALITIES = ("MRI", "ABETA_PET", "FDG_PET")
QUANTITATIVE_TOOL_BY_MODALITY = {
    "MRI": "mri.analyze",
    "ABETA_PET": "abeta.quantify",
    "FDG_PET": "fdg.quantify",
}
DEFAULT_VISUAL_REVIEW = {
    "MRI": {
        "regions": (
            "HIPPOCAMPUS", "ENTORHINAL_CORTEX", "MEDIAL_TEMPORAL_LOBE", "VENTRICLES",
        ),
        "question": (
            "复核 MRI 的整体及内侧颞叶结构：分别描述海马、内嗅皮层和内侧颞叶的左右侧"
            "萎缩或保留情况、脑室和脑沟扩大表现，并说明切面覆盖、运动伪影及定位可信度。"
        ),
    },
    "ABETA_PET": {
        "regions": (
            "FRONTAL_CORTEX", "PARIETAL_CORTEX", "POSTERIOR_CINGULATE",
            "PRECUNEUS",
        ),
        "question": (
            "复核 Aβ-PET 的皮层示踪剂分布：分别描述额叶、顶叶、后扣带、楔前叶和颞叶的"
            "皮层与白质对比、弥漫或局灶分布、左右差异，并说明配准、强度显示和伪影限制。"
        ),
    },
    "FDG_PET": {
        "regions": (
            "POSTERIOR_CINGULATE", "PRECUNEUS", "PARIETAL_CORTEX",
            "TEMPORAL_CORTEX",
        ),
        "question": (
            "复核 FDG-PET 的区域代谢分布：分别描述后扣带、楔前叶、顶叶、颞叶和额叶的"
            "相对低代谢或保留情况、左右对称性及是否呈典型区域模式，并说明配准、强度显示和伪影限制。"
        ),
    },
}


def execute_case(project_root: Path, config: dict[str, Any], case: CaseSpec, case_dir: Path) -> dict[str, Any]:
    started = time.monotonic()
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in ("steps", "images", "measurements"):
        (case_dir / name).mkdir(exist_ok=True)
    manifest = _prepare_inputs(case, config)
    write_json(case_dir / "input.json", manifest)
    write_json(case_dir / "input_manifest.json", manifest)
    write_json(case_dir / "resolved_config.json", redacted_snapshot(config))

    state = CaseState(
        case=case.case_id,
        visit=case.visit_id,
        clinical=dict((manifest.get("clinical") or {}).get("record") or {}),
        open_questions=["现有资料最支持哪一类临床阶段与病因判断？"],
    )
    for modality, item in manifest["modalities"].items():
        if item["status"] == "AVAILABLE":
            state.add_file(item["path"], modality=modality, source_kind="ORIGINAL", purpose=f"原始 {modality} 影像")
    state.save(case_dir)

    model = StructuredModelGateway(config, case_dir / "steps")
    registry = WorkbenchSkillRegistry(config)
    adapter = DynamicToolAdapter(project_root, config, case, case_dir, state, model_gateway=model)
    modalities = {name for name, item in manifest["modalities"].items() if item["status"] == "AVAILABLE"}
    available_modalities = modalities | ({"CLINICAL_RECORD"} if state.clinical else set())
    targets = enabled_execution_targets(config)
    catalog = registry.catalog(available_modalities=available_modalities, enabled_targets=targets, planner_only=True)
    write_json(case_dir / "skill_registry.json", {
        "registry_version": config.get("tools", {}).get("registry_version"),
        "enabled_execution_targets": sorted(targets),
        "skills": catalog,
    })
    background = _background(config, model, sorted(modalities))
    write_json(case_dir / "background.json", background)

    workflow = config.get("workflow", {})
    max_rounds = int(workflow.get("max_rounds", 16))
    max_calls = int(workflow.get("max_tool_calls", 24))
    no_progress_limit = int(workflow.get("no_progress_rounds_before_review", 2))
    no_progress = 0
    successful_actions: dict[str, str] = {}
    known_evidence: set[str] = set()
    recovery_pending = False
    stop_reason = "ROUND_BUDGET_EXHAUSTED"
    last_reflection: dict[str, Any] | None = None

    for round_number in range(1, max_rounds + 1):
        if _time_exhausted(started, workflow.get("max_case_seconds")):
            stop_reason = "CASE_TIME_BUDGET_EXHAUSTED"
            break
        state.counters["rounds"] = round_number
        compact_history(state, recent_full_rounds=int(config.get("context", {}).get("recent_full_rounds", 3)))
        context = build_planner_context(
            state,
            background=background,
            available_tools=catalog,
            workflow=workflow,
            context_config=config.get("context", {}),
        )
        context["visual_review"] = _visual_review_status(state, catalog)
        decision = _planner_step(
            model,
            config,
            context,
            state=state,
            registry=registry,
            catalog=catalog,
        )
        state.assessment = str(decision.get("assessment") or state.assessment)
        state.open_questions = [str(value) for value in decision.get("open_questions") or []]
        write_json(case_dir / "steps" / f"round_{round_number:03d}_planner.json", decision)

        if decision["decision"] == "FINISH":
            stop_reason = str(decision.get("stop_reason") or (
                "NO_FURTHER_ACTIONABLE_INFORMATION" if state.open_questions else "EVIDENCE_SUFFICIENT"
            ))
            break

        actions = list(decision["actions"])
        round_progress = False
        important_conflict = False
        for action_index, action in enumerate(actions, start=1):
            signature = _action_signature(action)
            reused_result_id = (
                None if action.get("parameters", {}).get("force_rerun") else successful_actions.get(signature)
            )
            if reused_result_id:
                result = state.result(reused_result_id)
                action_id = f"reuse_{round_number:03d}_{action_index:02d}"
                status = "REUSED"
            else:
                if state.counters["tool_calls"] >= max_calls:
                    stop_reason = "TOOL_CALL_BUDGET_EXHAUSTED"
                    break
                state.counters["tool_calls"] += 1
                action_id = f"action_{state.counters['tool_calls']:03d}"
                result = _execute_action(
                    action,
                    action_id=action_id,
                    state=state,
                    adapter=adapter,
                    model=model,
                    config=config,
                    case_dir=case_dir,
                )
                status = result["status"]
                if status == "COMPLETED":
                    successful_actions[signature] = str(result["result_id"])
            history_item = {
                "round": round_number,
                "action_id": action_id,
                "tool": action["tool"],
                "question": action["question"],
                "reason": action["reason"],
                "inputs": action["inputs"],
                "parameters": action["parameters"],
                "result_id": result["result_id"],
                "status": status,
            }
            if reused_result_id:
                reuse_note = (
                    "复用相同 result_id、regions 和 fields 的已有成功读取结果；未生成新结果。"
                    if action["tool"] == "results.read"
                    else "复用相同执行参数的已有成功结果；未生成新结果。"
                )
                history_item.update({
                    "reused": True,
                    "reuse_note": reuse_note,
                })
            state.add_history(history_item, case_dir / "history.jsonl")
            state.save(case_dir)
            if status == "COMPLETED":
                evidence = _evidence_keys(result)
                new_evidence = evidence - known_evidence
                known_evidence.update(evidence)
                round_progress = round_progress or bool(new_evidence)
                important_conflict = important_conflict or bool((result.get("content") or {}).get("conflicting_relations"))
        if stop_reason == "TOOL_CALL_BUDGET_EXHAUSTED":
            break
        if round_progress:
            no_progress = 0
            recovery_pending = False
        else:
            no_progress += 1
            if recovery_pending:
                stop_reason = "NO_ADDITIONAL_EVIDENCE_AFTER_REVIEW"
                break
        reflection_trigger = "IMPORTANT_CONFLICT" if important_conflict else "NO_PROGRESS" if no_progress >= no_progress_limit else None
        if reflection_trigger:
            if state.counters["reflection_calls"] >= int(workflow.get("max_reflection_calls", 2)):
                if reflection_trigger == "NO_PROGRESS":
                    stop_reason = "NO_FURTHER_INFORMATION_REFLECTION_BUDGET_EXHAUSTED"
                    break
                continue
            reflection = _reflection(model, config, state, catalog, reflection_trigger)
            last_reflection = reflection
            write_json(case_dir / "steps" / f"round_{round_number:03d}_reflection.json", reflection)
            if reflection.get("recommendation") == "CONTINUE":
                _record_reflection_continue(state, case_dir, round_number, reflection)
                if reflection_trigger == "NO_PROGRESS":
                    recovery_pending = True
            else:
                stop_reason = str(reflection.get("reason") or "NO_FURTHER_ACTIONABLE_INFORMATION")
                break
    else:
        stop_reason = "ROUND_BUDGET_EXHAUSTED"

    while _ensure_required_visual_review(
        state=state,
        registry=registry,
        catalog=catalog,
        adapter=adapter,
        model=model,
        config=config,
        case_dir=case_dir,
        round_number=int(state.counters["rounds"]),
        max_calls=max_calls,
    ) is not None:
        pass
    _ensure_reference_interpretation(
        state=state,
        registry=registry,
        catalog=catalog,
        adapter=adapter,
        model=model,
        config=config,
        case_dir=case_dir,
        round_number=int(state.counters["rounds"]),
        max_calls=max_calls,
    )
    reflection = last_reflection if last_reflection and last_reflection.get("recommendation") == "FINISH" else {
        "recommendation": "FINISH",
        "reason": stop_reason,
        "unresolved_questions": state.open_questions,
        "suggested_actions": [],
    }
    write_json(case_dir / "reflection.json", reflection)
    try:
        final = _final_decision(model, config, state, manifest, stop_reason, started)
    finally:
        state.counters["model_calls"] = model.calls
        state.save(case_dir)
    final["counters"] = dict(state.counters)
    write_json(case_dir / "result.json", final)
    (case_dir / "report.md").write_text(_render_report(final), encoding="utf-8")
    return final


def _prepare_inputs(case: CaseSpec, config: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    try:
        clinical, clinical_status = select_clinical_record(case, config)
    except InputError as exc:
        clinical = {}
        clinical_status = {"status": "ERROR", "reason": exc.code, "message": str(exc)}
        issues.append({"modality": "CLINICAL_RECORD", "code": exc.code, "message": str(exc)})
    modalities: dict[str, dict[str, Any]] = {}
    for modality, raw in case.modality_paths().items():
        if modality == "CLINICAL_RECORD":
            continue
        try:
            path, status = resolve_imaging_path(raw, modality, config)
        except InputError as exc:
            path = None
            status = {"status": "ERROR", "reason": exc.code, "message": str(exc)}
            issues.append({"modality": modality, "code": exc.code, "message": str(exc)})
        if path:
            setattr(case, {"MRI": "mri_path", "ABETA_PET": "abeta_pet_path", "FDG_PET": "fdg_pet_path"}[modality], path)
            status.update({"path": str(path), "size_bytes": path.stat().st_size})
        modalities[modality] = status
    return {
        "case_id": case.case_id,
        "visit_id": case.visit_id,
        "clinical": {**clinical_status, "record": clinical},
        "modalities": modalities,
        "missing_modalities": [name for name, item in modalities.items() if item["status"] != "AVAILABLE"],
        "preflight_issues": case.preflight_issues,
        "input_errors": issues,
    }


def _background(config: dict[str, Any], model: StructuredModelGateway, modalities: list[str]) -> dict[str, Any]:
    configured = {
        "source": "CONFIGURED",
        "background": config.get("medical", {}).get("guideline") or {},
        "questions": [item.get("name") for item in config.get("medical", {}).get("indicators") or []],
    }
    if not config.get("background", {}).get("generate_per_case", False):
        return configured
    return _generate_with_repairs(
        model,
        config,
        purpose="BACKGROUND",
        prompt_key="background",
        payload={"available_modalities": modalities},
        schema={
            "type": "object", "additionalProperties": False, "required": ["background", "questions"],
            "properties": {
                "background": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
                "questions": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 500}},
            },
        },
    )


def _planner_step(
    model: StructuredModelGateway,
    config: dict[str, Any],
    payload: dict[str, Any],
    *,
    state: CaseState,
    registry: WorkbenchSkillRegistry,
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    limit = int(config.get("workflow", {}).get("max_actions_per_round", 2))

    def validate(value: dict[str, Any]) -> None:
        decision = str(value.get("decision") or "")
        raw_actions = value.get("actions") or []
        if decision == "FINISH":
            if raw_actions:
                raise ToolError("PLANNER_FINISH_WITH_ACTIONS", "FINISH 决策的 actions 必须为空")
            visual_review = payload.get("visual_review") or {}
            if (
                visual_review.get("required")
                and visual_review.get("tool_available")
                and visual_review.get("status") == "PENDING"
            ):
                raise ToolError(
                    "PLANNER_VISUAL_REVIEW_INCOMPLETE",
                    "仍有已完成定量分析但未完成视觉覆盖的影像模态，不能 FINISH",
                )
            return
        value["actions"] = _validate_actions(
            raw_actions,
            state=state,
            registry=registry,
            catalog=catalog,
            limit=limit,
        )

    return _generate_with_repairs(
        model,
        config,
        purpose="PLANNER_STEP",
        prompt_key="planner_step",
        payload=_model_safe(payload),
        schema=_planner_schema(limit),
        semantic_validator=validate,
    )


def _generate_with_repairs(
    model: StructuredModelGateway,
    config: dict[str, Any],
    *,
    purpose: str,
    prompt_key: str,
    payload: dict[str, Any],
    schema: dict[str, Any],
    semantic_validator: Any = None,
) -> dict[str, Any]:
    attempts = int(config.get("workflow", {}).get("model_schema_repair_attempts", 1)) + 1
    last: Exception | None = None
    current = dict(payload)
    for attempt in range(attempts):
        try:
            value = model.generate(purpose=purpose, system_prompt=config["prompts"][prompt_key], payload=current, schema=schema)
            if semantic_validator is not None:
                semantic_validator(value)
            return value
        except (ModelError, ToolError) as exc:
            last = exc
            repairable = isinstance(exc, ToolError) or exc.code in {
                "MODEL_STRUCTURED_OUTPUT_SCHEMA_MISMATCH",
                "MODEL_JSON_INVALID",
                "MODEL_JSON_NOT_OBJECT",
                "REMOTE_MODEL_JOB_FAILED",
            }
            if not repairable or attempt + 1 >= attempts:
                raise
            current = {**payload, "previous_output_error": {"code": exc.code, "message": str(exc)[:1000]}, "repair_attempt": attempt + 1}
    raise last or ModelError("MODEL_CALL_FAILED", purpose)


def _validate_actions(
    actions: list[Any],
    *,
    state: CaseState,
    registry: WorkbenchSkillRegistry,
    catalog: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    if len(actions) > limit:
        raise ToolError("PLANNER_ACTION_LIMIT_EXCEEDED", f"每轮最多 {limit} 个动作")
    ready = {item["tool"] for item in catalog if item["availability"] == "READY"}
    known_before_round = {item["file_id"] for item in state.files} | {item["result_id"] for item in state.results}
    normalized = []
    if not actions:
        raise ToolError("PLANNER_ACT_WITHOUT_ACTIONS", "ACT 决策至少需要一个动作")
    for index, raw in enumerate(actions, start=1):
        if not isinstance(raw, dict):
            raise ToolError("PLANNER_ACTION_INVALID", f"第 {index} 个动作不是对象")
        tool = str(raw.get("tool") or "")
        if tool not in ready:
            raise ToolError("PLANNER_TOOL_UNAVAILABLE", f"Planner 选择了不可用工具: {tool}")
        inputs = [str(value) for value in raw.get("inputs") or []]
        parameters = dict(raw.get("parameters") or {})
        if tool == "clinical.read" and inputs == ["clinical"]:
            inputs = []
        if (
            tool in {"results.read", "roi.compare"}
            and not parameters.get("result_id")
            and len(inputs) == 1
            and inputs[0].startswith("result_")
        ):
            parameters["result_id"] = inputs[0]
        unknown = sorted(set(inputs) - known_before_round)
        if unknown:
            raise ToolError("PLANNER_INPUT_REFERENCE_INVALID", f"动作引用不存在或当轮新建的输入: {unknown}")
        descriptor = registry.require(tool)
        try:
            Draft202012Validator(descriptor.parameter_schema).validate(parameters)
        except ValidationError as exc:
            raise ToolError("PLANNER_PARAMETERS_INVALID", f"{tool} 参数无效: {exc.message}") from exc
        if tool == "clinical.read" and inputs:
            raise ToolError("CLINICAL_READ_INPUTS_INVALID", "clinical.read 直接读取病例临床资料，inputs 必须为空")
        if tool == "mri.analyze":
            if not inputs:
                mri_inputs = [
                    item["file_id"] for item in state.files
                    if item.get("modality") == "MRI" and item.get("source_kind") == "ORIGINAL"
                ]
                if len(mri_inputs) == 1:
                    inputs = mri_inputs
            if len(inputs) != 1 or not inputs[0].startswith("image_") or state.file(inputs[0])["modality"] != "MRI":
                raise ToolError("MRI_ANALYZE_INPUT_INVALID", "mri.analyze 需要恰好一个已有 MRI image_* 输入")
        if tool in {"abeta.quantify", "fdg.quantify"}:
            expected = "ABETA_PET" if tool.startswith("abeta") else "FDG_PET"
            mri_inputs = [
                item["file_id"] for item in state.files
                if item.get("modality") == "MRI" and item.get("source_kind") == "ORIGINAL"
            ]
            pet_inputs = [
                item["file_id"] for item in state.files
                if item.get("modality") == expected and item.get("source_kind") == "ORIGINAL"
            ]
            if not inputs and len(mri_inputs) == 1 and len(pet_inputs) == 1:
                inputs = [mri_inputs[0], pet_inputs[0]]
            if not inputs or any(not value.startswith("image_") for value in inputs):
                raise ToolError("PET_QUANTIFY_INPUT_INVALID", f"{tool} 需要已有 {expected} 影像输入")
            if len(inputs) == 1 and state.file(inputs[0])["modality"] == expected:
                if len(mri_inputs) == 1:
                    inputs = [mri_inputs[0], inputs[0]]
            modalities = {state.file(value)["modality"] for value in inputs}
            if modalities != {"MRI", expected}:
                raise ToolError("PET_QUANTIFY_INPUT_INVALID", f"{tool} 输入必须明确包含 MRI 和 {expected}")
        if tool == "hulu.observe" and (not inputs or len(inputs) > 4 or any(not value.startswith("image_") for value in inputs)):
            raise ToolError("HULU_INPUTS_INVALID", "hulu.observe 需要 1 至 4 个 image_* 输入")
        if tool == "hulu.observe" and not parameters.get("regions"):
            raise ToolError("HULU_TARGET_REGIONS_REQUIRED", "hulu.observe 必须明确至少一个目标脑区")
        if tool == "hulu.observe" and len(inputs) == 1 and state.file(inputs[0]).get("source_kind") == "ORIGINAL":
            preferred = _visual_review_inputs(state, [str(state.file(inputs[0]).get("modality") or "")])
            if preferred:
                inputs = preferred
        if tool == "hulu.observe" and len({state.file(value)["modality"] for value in inputs}) != 1:
            raise ToolError(
                "HULU_MODALITY_SCOPE_INVALID",
                "hulu.observe 的一次调用只能观察一个模态；跨模态关系应先由 image.render 生成配准叠加视图",
            )
        if tool in {"results.read", "roi.compare"}:
            result_id = str(parameters.get("result_id") or "")
            if result_id not in known_before_round:
                raise ToolError("RESULT_REFERENCE_INVALID", f"{tool} 引用了不存在的结果: {result_id}")
            if inputs and set(inputs) != {result_id}:
                raise ToolError("RESULT_INPUTS_INVALID", f"{tool} 的 inputs 只能引用其 result_id")
            inputs = [result_id]
        if tool == "image.register":
            image_refs = {str(parameters.get("moving") or ""), str(parameters.get("fixed") or "")}
            if not image_refs.issubset(known_before_round) or any(not value.startswith("image_") for value in image_refs):
                raise ToolError("IMAGE_REGISTRATION_REFERENCE_INVALID", "image.register 的 moving/fixed 必须引用已有 image_*")
            moving = state.file(str(parameters["moving"]))
            fixed = state.file(str(parameters["fixed"]))
            if moving["modality"] not in {"ABETA_PET", "FDG_PET"} or fixed["modality"] != "MRI":
                raise ToolError("IMAGE_REGISTRATION_MODALITY_INVALID", "image.register 仅支持 PET moving 与 MRI fixed")
            if set(inputs) != image_refs:
                raise ToolError("IMAGE_REGISTRATION_INPUTS_INVALID", "image.register 的 inputs 必须与 moving/fixed 一致")
        if tool == "image.render":
            if any(not value.startswith("image_") for value in inputs):
                raise ToolError("IMAGE_RENDER_INPUTS_INVALID", "image.render 的 inputs 只能引用 image_*")
            mode = str(parameters.get("mode") or "")
            result_id = parameters.get("result_id")
            if result_id is not None and str(result_id) not in known_before_round:
                raise ToolError("IMAGE_RENDER_RESULT_REFERENCE_INVALID", "image.render 引用了不存在的量化结果")
            if mode in {"label_overlay", "registered_overlay"} and len(inputs) != 2:
                raise ToolError("IMAGE_RENDER_INPUT_COUNT_INVALID", f"{mode} 需要恰好两个影像输入")
            if mode == "roi_crop" and (len(inputs) != 2 or not result_id or not parameters.get("regions")):
                raise ToolError("ROI_CROP_PARAMETERS_INVALID", "roi_crop 需要底图、标签图、result_id 和 regions")
            if mode == "roi_value_map" and (len(inputs) not in {1, 2} or not result_id or not parameters.get("metric")):
                raise ToolError("ROI_VALUE_MAP_PARAMETERS_INVALID", "roi_value_map 需要标签图、result_id 和 metric")
            if mode == "roi_chart" and (inputs or not result_id or not parameters.get("metric")):
                raise ToolError("ROI_CHART_PARAMETERS_INVALID", "roi_chart 不接收影像输入，并需要 result_id 和 metric")
            if mode == "suvr_map" and (len(inputs) != 1 or not result_id):
                raise ToolError("SUVR_MAP_PARAMETERS_INVALID", "suvr_map 需要一个配准 PET 输入和包含实际参考均值的 result_id")
        if tool == "medgemma.explain":
            ids = [str(value) for value in parameters.get("result_ids") or []]
            if any(value not in known_before_round for value in ids):
                raise ToolError("MEDGEMMA_RESULT_REFERENCE_INVALID", "MedGemma 引用了不存在的结果")
            if any(value not in ids for value in inputs):
                raise ToolError("MEDGEMMA_INPUTS_INVALID", "MedGemma 的 inputs 只能引用 parameters.result_ids")
            inputs = list(dict.fromkeys(ids))
        normalized.append({
            "tool": tool,
            "question": str(raw.get("question") or "").strip(),
            "inputs": inputs,
            "parameters": parameters,
            "reason": str(raw.get("reason") or "").strip(),
        })
    return normalized


def _action_signature(action: dict[str, Any]) -> str:
    tool = str(action["tool"])
    parameters = dict(action.get("parameters") or {})
    if tool == "results.read":
        value = {
            "tool": tool,
            "result_id": str(parameters.get("result_id") or ""),
            "regions": sorted({str(item).upper().replace("-", "_") for item in parameters.get("regions") or []}),
            "fields": sorted({str(item) for item in parameters.get("fields") or []}),
        }
    else:
        if tool == "image.register":
            parameters.pop("purpose", None)
        value = {
            "tool": tool,
            "inputs": list(action.get("inputs") or []),
            "parameters": parameters,
        }
        if tool in {"hulu.observe", "medgemma.explain"}:
            value["question"] = " ".join(str(action.get("question") or "").split())
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _evidence_keys(result: dict[str, Any]) -> set[str]:
    if str(result.get("status") or "").upper() != "COMPLETED":
        return set()
    content = result.get("content") or {}
    evidence: set[str] = set()
    facts = content.get("facts")
    if isinstance(facts, dict):
        for key, value in facts.items():
            if value is not None and str(value).strip():
                evidence.add(_evidence_key("fact", key, value))
    rows = content.get("measurements") or []
    if result.get("tool") in {"mri.analyze", "abeta.quantify", "fdg.quantify"} and not rows:
        return set()
    if result.get("tool") == "results.read":
        if content.get("requested_regions") and not rows:
            return set()
        requested_fields = content.get("requested_fields") or []
        if requested_fields and set(requested_fields).issubset(set(content.get("missing_fields") or [])) and not rows:
            return set()
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and row.get("value") is not None:
                evidence.add(_evidence_key(
                    "measurement",
                    row.get("region"),
                    row.get("metric"),
                    row.get("value"),
                    row.get("unit"),
                    content.get("reference_region"),
                    content.get("suvr_profile_id"),
                ))
    for key in (
        "reference_region", "reference_mean", "suvr_profile_id", "suvr_profile_ids",
        "normative_profile_ids", "registration_qc", "transform_manifest",
    ):
        value = content.get(key)
        if value not in (None, "", [], {}):
            evidence.add(_evidence_key(key, value))
    if result.get("tool") == "image.render" and content.get("output_path"):
        evidence.add(_evidence_key("view", content.get("mode"), content.get("output_path")))
    if result.get("tool") in {"hulu.observe", "medgemma.explain"}:
        for key in (
            "answer", "findings", "observations", "supporting_relations",
            "conflicting_relations", "reference_interpretations",
        ):
            value = content.get(key)
            if value not in (None, "", [], {}):
                evidence.add(_evidence_key(result.get("tool"), key, value))
    return evidence


def _evidence_key(*values: Any) -> str:
    return json.dumps(values, ensure_ascii=False, sort_keys=True, default=str)


def _visual_review_status(state: CaseState, catalog: list[dict[str, Any]]) -> dict[str, Any]:
    available, attempted, completed, result_ids = _visual_review_coverage(state)
    analyzed = {
        modality for modality, tool in QUANTITATIVE_TOOL_BY_MODALITY.items()
        if any(result.get("tool") == tool and result.get("status") == "COMPLETED" for result in state.results)
    } & available
    analysis_ready = bool(available) and analyzed == available
    ready = available if analysis_ready else set()
    tool_available = any(
        item.get("tool") == "hulu.observe" and item.get("availability") == "READY"
        for item in catalog
    )
    pending = ready - attempted
    failed = attempted - completed
    if not available:
        status = "NOT_REQUIRED"
    elif completed == available:
        status = "COMPLETED"
    elif pending:
        status = "PENDING"
    elif failed:
        status = "ATTEMPTED_WITH_FAILURE"
    elif not analysis_ready:
        status = "WAITING_FOR_ANALYSIS"
    else:
        status = "PENDING"
    return {
        "required": bool(available),
        "status": status,
        "tool_available": tool_available,
        "available_modalities": sorted(available),
        "analysis_completed_modalities": sorted(analyzed),
        "waiting_for_analysis_modalities": sorted(available - analyzed),
        "attempted_modalities": sorted(attempted),
        "completed_modalities": sorted(completed),
        "pending_modalities": sorted(pending),
        "incomplete_modalities": sorted(available - completed),
        "failed_modalities": sorted(failed),
        "result_ids": result_ids,
    }


def _visual_review_coverage(state: CaseState) -> tuple[set[str], set[str], set[str], list[str]]:
    available = {
        str(item.get("modality"))
        for item in state.files
        if item.get("source_kind") == "ORIGINAL" and item.get("modality") in IMAGING_MODALITIES
    }
    attempted: set[str] = set()
    completed: set[str] = set()
    result_ids: list[str] = []
    for result in state.results:
        if result.get("tool") != "hulu.observe":
            continue
        result_ids.append(str(result.get("result_id")))
        modalities = {
            str(state.file(ref).get("modality"))
            for ref in result.get("inputs") or []
            if str(ref).startswith("image_") and state.has_ref(str(ref))
        } & available
        attempted.update(modalities)
        if result.get("status") == "COMPLETED":
            completed.update(_covered_hulu_modalities(state, result, modalities))
    return available, attempted, completed, result_ids


def _covered_hulu_modalities(state: CaseState, result: dict[str, Any], modalities: set[str]) -> set[str]:
    content = result.get("content") or {}
    observations = content.get("observations") or []
    if not isinstance(observations, list):
        return set()
    targets = {_visual_key(value) for value in content.get("target_regions") or [] if str(value).strip()}
    if not targets:
        return set()
    target_laterality = _visual_key(content.get("target_laterality"))
    covered_refs: set[str] = set()
    for ref in result.get("inputs") or []:
        ref_observations = [item for item in observations if isinstance(item, dict) and item.get("artifact_ref") == ref]
        expected_modality = _visual_key(state.file(str(ref)).get("modality")) if state.has_ref(str(ref)) else ""
        if any(_visual_key(item.get("modality")) != expected_modality for item in ref_observations):
            continue
        observed_regions = {_visual_key(item.get("region")) for item in ref_observations if str(item.get("region") or "").strip()}
        if not ref_observations or not targets.issubset(observed_regions):
            continue
        if target_laterality and not any(
            _visual_key(item.get("region")) in targets
            and _visual_key(item.get("laterality")) == target_laterality
            for item in ref_observations
        ):
            continue
        if ref_observations:
            covered_refs.add(str(ref))
    return {
        modality for modality in modalities
        if all(
            str(ref) in covered_refs
            for ref in result.get("inputs") or []
            if str(ref).startswith("image_") and state.file(str(ref)).get("modality") == modality
        )
    }


def _visual_key(value: Any) -> str:
    return "_".join(str(value or "").strip().upper().replace("-", " ").split())


def _visual_review_inputs(state: CaseState, target_modalities: list[str]) -> list[str]:
    selected: list[str] = []
    for modality in target_modalities:
        candidates = [item for item in state.files if item.get("modality") == modality]
        preferred_views = (
            ("suvr_map", "registered_overlay", "roi_value_map", "roi_crop", "slices", "label_overlay")
            if modality in {"ABETA_PET", "FDG_PET"}
            else ("roi_crop", "label_overlay", "slices", "registered_overlay", "roi_value_map")
        )
        match = None
        for purpose in preferred_views:
            match = next((
                item for item in reversed(candidates)
                if item.get("format") in {"PNG", "JPEG"}
                and str(item.get("purpose") or "").strip().lower() == purpose
            ), None)
            if match is not None:
                break
        if match is None and modality in {"ABETA_PET", "FDG_PET"}:
            derived_nifti_purposes = ("suvr_map", "registered", "registration_volume")
            for purpose in derived_nifti_purposes:
                match = next((
                    item for item in reversed(candidates)
                    if item.get("source_kind") == "DERIVED"
                    and item.get("format") in {"NIFTI", "NIFTI_GZ"}
                    and str(item.get("purpose") or "").strip().lower().endswith(purpose)
                ), None)
                if match is not None:
                    break
        if match is None:
            match = next((item for item in candidates if item.get("source_kind") == "ORIGINAL"), None)
        if match:
            selected.append(str(match["file_id"]))
    return selected


def _ensure_required_visual_review(
    *,
    state: CaseState,
    registry: WorkbenchSkillRegistry,
    catalog: list[dict[str, Any]],
    adapter: DynamicToolAdapter,
    model: StructuredModelGateway,
    config: dict[str, Any],
    case_dir: Path,
    round_number: int,
    max_calls: int,
) -> dict[str, Any] | None:
    review = _visual_review_status(state, catalog)
    pending = sorted(set(review["available_modalities"]) - set(review["attempted_modalities"]))
    if not pending or not review["tool_available"] or state.counters["tool_calls"] >= max_calls:
        return None
    modality = pending[0]
    inputs = _visual_review_inputs(state, [modality])
    if not inputs:
        return None
    review_spec = DEFAULT_VISUAL_REVIEW[modality]
    action = _validate_actions([{
        "tool": "hulu.observe",
        "question": review_spec["question"],
        "inputs": inputs,
        "parameters": {"regions": list(review_spec["regions"]), "target_laterality": "BILATERAL"},
        "reason": f"{modality} 已完成现有分析但尚无逐脑区有效视觉观察；最终综合前补充一次单模态复核。",
    }], state=state, registry=registry, catalog=catalog, limit=1)[0]
    state.counters["tool_calls"] += 1
    action_id = f"action_{state.counters['tool_calls']:03d}"
    result = _execute_action(
        action,
        action_id=action_id,
        state=state,
        adapter=adapter,
        model=model,
        config=config,
        case_dir=case_dir,
    )
    state.add_history({
        "round": round_number,
        "action_id": action_id,
        **action,
        "result_id": result["result_id"],
        "status": result["status"],
        "mandatory_visual_review": True,
    }, case_dir / "history.jsonl")
    state.save(case_dir)
    return result


def _ensure_reference_interpretation(
    *,
    state: CaseState,
    registry: WorkbenchSkillRegistry,
    catalog: list[dict[str, Any]],
    adapter: DynamicToolAdapter,
    model: StructuredModelGateway,
    config: dict[str, Any],
    case_dir: Path,
    round_number: int,
    max_calls: int,
) -> dict[str, Any] | None:
    """Ask the existing MedGemma tool once for measured results lacking a reference interpretation."""

    ready = {item["tool"] for item in catalog if item.get("availability") == "READY"}
    if "medgemma.explain" not in ready or state.counters["tool_calls"] >= max_calls:
        return None
    interpreted = {
        str(entry.get("result_id") or "")
        for item in state.results
        if item.get("tool") == "medgemma.explain" and item.get("status") == "COMPLETED"
        for entry in ((item.get("content") or {}).get("reference_interpretations") or [])
        if isinstance(entry, dict) and entry.get("result_id")
    }
    pending = [
        item for item in state.results
        if item.get("tool") in set(QUANTITATIVE_TOOL_BY_MODALITY.values())
        and item.get("status") == "COMPLETED"
        and not ((item.get("content") or {}).get("normative_profile_ids") or [])
        and str(item.get("result_id") or "") not in interpreted
    ]
    if not pending:
        return None
    result_ids = [str(item["result_id"]) for item in pending]
    targets = _reference_query_context(state, pending)
    action = _validate_actions([{
        "tool": "medgemma.explain",
        "question": (
            "请结合患者年龄、性别以及每个量化结果的模态、脑区、指标、单位、示踪剂、参考区和处理方法，"
            "给出通常参考范围或判断界值及适用条件；没有输入参考资料时，如医学知识可支持解释，"
            "请明确标为未经外部核实的暂定参考，而不是直接拒绝解释。"
            f"本次查询条件：{json.dumps(targets, ensure_ascii=False)}"
        ),
        "inputs": result_ids,
        "parameters": {"result_ids": result_ids},
        "reason": "现有量化结果缺少适用参考解释，最终综合前使用已有 MedGemma 接口补充参考条件。",
    }], state=state, registry=registry, catalog=catalog, limit=1)[0]
    state.counters["tool_calls"] += 1
    action_id = f"action_{state.counters['tool_calls']:03d}"
    result = _execute_action(
        action,
        action_id=action_id,
        state=state,
        adapter=adapter,
        model=model,
        config=config,
        case_dir=case_dir,
    )
    state.add_history({
        "round": round_number,
        "action_id": action_id,
        **action,
        "result_id": result["result_id"],
        "status": result["status"],
        "required_reference_interpretation": True,
    }, case_dir / "history.jsonl")
    state.save(case_dir)
    return result


def _execute_action(
    action: dict[str, Any],
    *,
    action_id: str,
    state: CaseState,
    adapter: DynamicToolAdapter,
    model: StructuredModelGateway,
    config: dict[str, Any],
    case_dir: Path,
) -> dict[str, Any]:
    action_dir = case_dir / "steps" / action_id
    action_dir.mkdir(parents=True, exist_ok=True)
    write_json(action_dir / "request.json", action)
    started = time.monotonic()
    retry_limit = int(config.get("workflow", {}).get("transient_retry_attempts", 1))
    max_calls = int(config.get("workflow", {}).get("max_tool_calls", 24))
    attempt_records: list[dict[str, Any]] = []
    content: dict[str, Any] | None = None
    last_error: Exception | None = None
    for attempt in range(retry_limit + 1):
        attempt_started = time.monotonic()
        try:
            if action["tool"] == "hulu.observe":
                content = _hulu_observe(model, config, state, action, action_id)
            elif action["tool"] == "medgemma.explain":
                content = _medgemma_explain(model, config, state, action)
            else:
                content = adapter.execute(action["tool"], action["inputs"], action["parameters"])
            attempt_records.append({"attempt": attempt + 1, "status": "COMPLETED", "elapsed_seconds": round(time.monotonic() - attempt_started, 3)})
            break
        except Exception as exc:
            last_error = exc
            code = str(getattr(exc, "code", type(exc).__name__.upper()))
            attempt_records.append({
                "attempt": attempt + 1,
                "status": "FAILED",
                "error_code": code,
                "error_message": str(exc),
                "elapsed_seconds": round(time.monotonic() - attempt_started, 3),
            })
            can_retry = attempt < retry_limit and _is_transient_error(code) and state.counters["tool_calls"] < max_calls
            if not can_retry:
                break
            state.counters["tool_calls"] += 1

    write_json(action_dir / "attempts.json", {"attempts": attempt_records})
    try:
        if content is None:
            assert last_error is not None
            raise last_error
        status = "COMPLETED" if str(content.get("status") or "PASS").upper() not in {"FAILED", "ERROR", "BLOCKED", "NOT_AVAILABLE"} else "FAILED"
        result = state.add_result(
            tool=action["tool"], question=action["question"], inputs=action["inputs"],
            content=content, status=status, limitations=[str(value) for value in content.get("limitations") or []],
        )
        if status == "COMPLETED":
            _register_derived_files(state, result, content)
            _persist_measurements(case_dir, result)
        write_json(action_dir / "response.json", result)
        write_json(action_dir / "status.json", {
            "status": status,
            "attempt_count": len(attempt_records),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        })
        return result
    except Exception as exc:
        code = str(getattr(exc, "code", type(exc).__name__.upper()))
        result = state.add_result(
            tool=action["tool"], question=action["question"], inputs=action["inputs"],
            content={"error_code": code, "message": str(exc)}, status="FAILED",
        )
        write_json(action_dir / "response.json", result)
        write_json(action_dir / "status.json", {
            "status": "FAILED",
            "attempt_count": len(attempt_records),
            "error_code": code,
            "error_message": str(exc),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        })
        return result


def _is_transient_error(code: str) -> bool:
    normalized = code.upper()
    explicit = {
        "REMOTE_HTTP_TIMEOUT",
        "REMOTE_INFERENCE_UNAVAILABLE",
        "REMOTE_INFERENCE_DISCONNECTED",
        "REMOTE_MODEL_TIMEOUT",
        "REMOTE_UPLOAD_TIMEOUT",
        "REMOTE_UPLOAD_DISCONNECTED",
        "HULU_BATCH_TIMEOUT",
        "HULU_WORKER_RESULT_MISSING",
    }
    return normalized in explicit or normalized.endswith(("_TIMEOUT", "_TEMPORARY_UNAVAILABLE"))


def _hulu_observe(model: StructuredModelGateway, config: dict[str, Any], state: CaseState, action: dict[str, Any], action_id: str) -> dict[str, Any]:
    selected = [state.file(value) for value in action["inputs"]]
    regions = [str(value) for value in action.get("parameters", {}).get("regions") or []]
    laterality = action.get("parameters", {}).get("target_laterality")
    image_context = [{
        "artifact_ref": item["file_id"],
        "modality": item["modality"],
        "purpose": item["purpose"],
        "source_kind": item["source_kind"],
        "space": item.get("space"),
        "format": item.get("format"),
        "target_regions": regions,
        "target_laterality": laterality,
    } for item in selected]
    prompt = (
        config["prompts"]["hulu_observe"]
        + "\n\n当前问题：" + action["question"]
        + "\n所选图像及观察目标：" + json.dumps(image_context, ensure_ascii=False)
    )
    task = {
        "task_id": action_id,
        "artifact_ref": selected[0]["file_id"],
        "modality": selected[0]["modality"],
        "inputs": [{
            "artifact_ref": item["file_id"],
            "image_path": item["path"],
            "role": item["purpose"],
            "source_kind": "RAW" if item["source_kind"] == "ORIGINAL" else "DERIVED",
            "modality": item["modality"],
            "space": item.get("space"),
            "region": ",".join(regions) or None,
            "display": {
                "format": item.get("format"),
                "purpose": item["purpose"],
                "target_laterality": laterality,
                "question": action["question"],
            },
        } for item in selected],
        "prompt": prompt,
        "output_schema": _hulu_schema(),
    }
    response = model.run_hulu_batch(case_id=state.case, tasks=[task])
    row = next((value for value in response.get("results") or [] if value.get("task_id") == action_id), None)
    if not isinstance(row, dict) or str(row.get("status")).lower() != "completed":
        raise ModelError("HULU_OBSERVATION_FAILED", json.dumps(row, ensure_ascii=False)[:1600])
    parsed = row.get("parsed_output")
    if not isinstance(parsed, dict):
        raise ModelError("HULU_OBSERVATION_INVALID", "Hulu 未返回结构化观察")
    try:
        Draft202012Validator(_hulu_schema()).validate(parsed)
    except ValidationError as exc:
        raise ModelError("HULU_OBSERVATION_SCHEMA_MISMATCH", exc.message) from exc
    _validate_hulu_observation_coverage(
        parsed,
        action["inputs"],
        regions,
        target_laterality=laterality,
        expected_modalities={ref: str(state.file(ref)["modality"]) for ref in action["inputs"]},
    )
    limitations = [str(value) for value in parsed.get("limitations") or []]
    if not str(parsed.get("answer") or "").strip() and not parsed.get("findings"):
        limitations = _merge_questions(limitations, ["Hulu 调用成功，但未能就当前具体问题提供明确观察信息。"])
    return {
        "status": "PASS",
        **parsed,
        "limitations": limitations,
        "observation_question": action["question"],
        "target_regions": regions,
        "target_laterality": laterality,
        "combination_mode": row.get("combination_mode"),
        "input_preprocessing": row.get("input_preprocessing"),
        "runtime_details": {
            "effective_nii_num_slices": row.get("effective_nii_num_slices"),
            "model_provenance": row.get("model_provenance"),
            "token_budget": row.get("token_budget"),
        },
    }


def _validate_hulu_observation_coverage(
    parsed: dict[str, Any],
    input_refs: list[str],
    target_regions: list[str],
    *,
    target_laterality: str | None = None,
    expected_modalities: dict[str, str] | None = None,
) -> None:
    observations = list(parsed.get("observations") or [])
    expected_regions = {_visual_key(value) for value in target_regions if str(value).strip()}
    if not expected_regions:
        raise ModelError("HULU_TARGET_REGIONS_REQUIRED", "Hulu 视觉观察必须包含至少一个目标脑区")
    input_set = set(input_refs)
    if any(
        str(item.get("artifact_ref") or "") not in input_set
        for item in observations
        if isinstance(item, dict)
    ):
        raise ModelError("HULU_OBSERVATION_REFERENCE_INVALID", "Hulu observation 引用了未送入推理的图像")
    missing: dict[str, list[str]] = {}
    for ref in input_refs:
        selected = [item for item in observations if isinstance(item, dict) and item.get("artifact_ref") == ref]
        if expected_modalities and any(
            _visual_key(item.get("modality")) != _visual_key(expected_modalities[ref])
            for item in selected
        ):
            raise ModelError("HULU_OBSERVATION_MODALITY_INVALID", f"{ref} 的 observation modality 与输入图像不一致")
        observed_regions = {_visual_key(item.get("region")) for item in selected}
        absent = sorted(expected_regions - observed_regions)
        if target_laterality:
            expected_laterality = _visual_key(target_laterality)
            if not any(
                _visual_key(item.get("region")) in expected_regions
                and _visual_key(item.get("laterality")) == expected_laterality
                for item in selected
            ):
                absent.append(f"LATERALITY:{expected_laterality}")
        if not selected or absent:
            missing[ref] = absent or ["ANY_SPECIFIC_OBSERVATION"]
    if missing:
        raise ModelError(
            "HULU_OBSERVATION_COVERAGE_INCOMPLETE",
            f"Hulu 未逐输入覆盖全部观察目标: {json.dumps(missing, ensure_ascii=False)}",
        )


def _medgemma_explain(model: StructuredModelGateway, config: dict[str, Any], state: CaseState, action: dict[str, Any]) -> dict[str, Any]:
    ids = [str(value) for value in action["parameters"]["result_ids"]]
    selected = _prefer_focused_results([state.result(value) for value in ids])
    schema = {
        "type": "object", "additionalProperties": False,
        "required": [
            "answer", "used_results", "supporting_relations", "conflicting_relations",
            "unresolved_questions", "reference_interpretations",
        ],
        "properties": {
            "answer": {"type": "string", "maxLength": 5000},
            "used_results": {"type": "array", "maxItems": 32, "items": {"type": "string"}},
            "supporting_relations": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
            "conflicting_relations": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
            "unresolved_questions": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
            "reference_interpretations": {
                "type": "array", "maxItems": 32,
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["result_id", "status", "basis", "summary"],
                    "properties": {
                        "result_id": {"type": "string", "maxLength": 80},
                        "status": {"enum": ["AVAILABLE", "PARTIAL", "UNAVAILABLE"]},
                        "basis": {"enum": ["INPUT_REFERENCE", "MODEL_KNOWLEDGE", "NONE"]},
                        "summary": {"type": "string", "maxLength": 1200},
                    },
                },
            },
        },
    }
    def validate(value: dict[str, Any]) -> None:
        used = {str(item) for item in value["used_results"]}
        if not used.issubset(ids):
            raise ToolError("MEDGEMMA_RESULT_REFERENCE_INVALID", "MedGemma 返回了未提供的 result_id")
        if used != set(ids):
            raise ToolError("MEDGEMMA_RESULT_COVERAGE_INVALID", "MedGemma 必须解释本次提交的全部 result_id")
        interpretations = value["reference_interpretations"]
        interpreted = [str(item["result_id"]) for item in interpretations]
        if len(interpreted) != len(set(interpreted)) or set(interpreted) != used:
            raise ToolError(
                "MEDGEMMA_REFERENCE_COVERAGE_INVALID",
                "MedGemma 必须为每个 used_result 提供且只提供一条 reference_interpretation",
            )
        if any(
            item["status"] in {"AVAILABLE", "PARTIAL"} and item["basis"] == "NONE"
            for item in interpretations
        ):
            raise ToolError(
                "MEDGEMMA_REFERENCE_BASIS_INVALID",
                "可用或部分可用的参考解释必须说明来自输入参考资料或模型医学知识",
            )

    value = _generate_with_repairs(
        model, config, purpose="MEDICAL_EXPLANATION", prompt_key="medgemma_explain",
        payload={
            "question": action["question"],
            "clinical": state.clinical,
            "reference_query": _reference_query_context(state, selected),
            "results": _model_safe(_results_for_model(selected)),
            "reference_note": "reference_profile 是本次定量处理配置，不等同于年龄匹配正常范围；当前无外部检索。",
        },
        schema=schema, semantic_validator=validate,
    )
    return {"status": "PASS", **value}


def _reference_query_context(state: CaseState, results: list[dict[str, Any]]) -> dict[str, Any]:
    targets: list[dict[str, Any]] = []
    for result in results:
        content = result.get("content") or {}
        measurements = [item for item in content.get("measurements") or [] if isinstance(item, dict)]
        targets.append({
            "result_id": str(result.get("result_id") or ""),
            "modality": str(content.get("modality") or ""),
            "regions": list(dict.fromkeys(
                str(item.get("region")) for item in measurements if item.get("region")
            )),
            "metrics": list(dict.fromkeys(
                str(item.get("metric")) for item in measurements if item.get("metric")
            )),
        })
    return {
        "age_at_visit": state.clinical.get("age_at_visit"),
        "sex": state.clinical.get("sex"),
        "targets": targets,
    }


def _reflection(model: StructuredModelGateway, config: dict[str, Any], state: CaseState, catalog: list[dict[str, Any]], trigger: str) -> dict[str, Any]:
    maximum = int(config.get("workflow", {}).get("max_reflection_calls", 2))
    if state.counters["reflection_calls"] >= maximum:
        return {"recommendation": "FINISH", "reason": "REFLECTION_BUDGET_EXHAUSTED", "unresolved_questions": state.open_questions, "suggested_actions": []}
    state.counters["reflection_calls"] += 1
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["recommendation", "reason", "unresolved_questions", "suggested_actions"],
        "properties": {
            "recommendation": {"enum": ["CONTINUE", "FINISH"]},
            "reason": {"type": "string", "maxLength": 2400},
            "unresolved_questions": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
            "suggested_actions": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 800}},
        },
    }
    return _generate_with_repairs(
        model, config, purpose="REFLECTION", prompt_key="reflection",
        payload={
            "trigger": trigger, "assessment": state.assessment, "open_questions": state.open_questions,
            "results": _model_safe(_results_for_model(state.results)), "history": state.history, "available_tools": catalog,
        }, schema=schema,
    )


def _final_decision(model: StructuredModelGateway, config: dict[str, Any], state: CaseState, manifest: dict[str, Any], stop_reason: str, started: float) -> dict[str, Any]:
    substantive = [item for item in state.results if _evidence_keys(item)]
    if not substantive:
        raise ModelError("SUBSTANTIVE_CASE_EVIDENCE_MISSING", "没有可用于最终综合的实质病例证据")
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["final_class", "clinical_stage", "etiologic_impression", "biomarker_summary", "confidence", "key_findings", "supporting_results", "conflicting_results", "diagnostic_reason", "limitations"],
        "properties": {
            "final_class": {"enum": ["AD", "MCI", "CN"]},
            "clinical_stage": {"enum": ["AD", "MCI", "CN"]},
            "etiologic_impression": {"type": "string", "maxLength": 2400},
            "biomarker_summary": {"type": "object"},
            "confidence": {"type": ["number", "string"]},
            "key_findings": {"type": "array", "maxItems": 32, "items": {"type": "string", "maxLength": 1200}},
            "supporting_results": {"type": "array", "maxItems": 64, "items": {"type": "string"}},
            "conflicting_results": {"type": "array", "maxItems": 64, "items": {"type": "string"}},
            "diagnostic_reason": {"type": "string", "maxLength": 6000},
            "limitations": {"type": "array", "maxItems": 32, "items": {"type": "string", "maxLength": 1200}},
        },
    }
    allowed = {item["result_id"] for item in state.results}
    supporting_allowed = {item["result_id"] for item in substantive}
    interpretation_constraints = _final_interpretation_constraints(state)

    def validate(value: dict[str, Any]) -> None:
        _normalize_final_references(value, allowed)
        if not set(value["supporting_results"]).issubset(allowed) or not set(value["conflicting_results"]).issubset(allowed):
            raise ToolError("FINAL_RESULT_REFERENCE_INVALID", "最终综合引用了不存在的 result_id")
        if not set(value["supporting_results"]).issubset(supporting_allowed):
            raise ToolError(
                "FINAL_SUPPORTING_RESULT_NOT_SUBSTANTIVE",
                f"支持证据必须引用含实际信息的结果；可用 result_id: {sorted(supporting_allowed)}",
            )
        _validate_final_interpretation(value)

    value = _generate_with_repairs(
        model, config, purpose="FINAL_DECISION", prompt_key="final_decision",
        payload={
            "case": {"case_id": state.case, "visit_id": state.visit}, "clinical": state.clinical,
            "input_modalities": {
                name: item.get("status") for name, item in (manifest.get("modalities") or {}).items()
            },
            "results": _model_safe(_results_for_model(state.results)),
            "history": state.history, "stop_reason": stop_reason,
            "interpretation_constraints": interpretation_constraints,
        }, schema=schema, semantic_validator=validate,
    )
    missing = list(manifest.get("missing_modalities") or [])
    failed = _failed_step_records(state)
    unresolved_failures = [item for item in failed if item["recovery_status"] == "UNRESOLVED"]
    limitations = _merge_questions(value["limitations"], [f"缺少模态：{item}" for item in missing])
    limitations = _merge_questions(limitations, _visual_review_limitations(state))
    limited = bool(missing or unresolved_failures or "BUDGET_EXHAUSTED" in stop_reason or limitations)
    return {
        "case_id": state.case,
        "visit_id": state.visit,
        **value,
        "candidate_class": value["final_class"],
        "candidate_scope": "研究用途 AD/MCI/CN 暂定分类，不是临床确诊",
        "limitations": limitations,
        "missing_information": missing,
        "failed_steps": failed,
        "evidence_metrics": _report_measurements(state.results),
        "visual_observations": _report_visual_observations(state.results),
        "run_status": "COMPLETED_WITH_LIMITATIONS" if limited else "COMPLETED",
        "stop_reason": stop_reason,
        "counters": state.counters,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def _visual_review_limitations(state: CaseState) -> list[str]:
    available, attempted, completed, _result_ids = _visual_review_coverage(state)
    values: list[str] = []
    failed = sorted(attempted - completed)
    pending = sorted(available - attempted)
    if failed:
        values.append(f"Hulu 视觉复核已尝试但未成功，未获得以下模态的有效视觉观察：{'、'.join(failed)}。")
    if pending:
        values.append(f"最终综合前未能执行以下已提供影像模态的 Hulu 视觉复核：{'、'.join(pending)}。")
    return values


def _normalize_final_references(value: dict[str, Any], allowed: set[str]) -> None:
    for key, destination in (("supporting_results", "key_findings"), ("conflicting_results", "limitations")):
        original = [str(item) for item in value.get(key) or []]
        references: list[str] = []
        descriptions: list[str] = []
        invalid: list[str] = []
        for text in original:
            if text in allowed:
                references.append(text)
            elif text.startswith("result_"):
                invalid.append(text)
            else:
                descriptions.append(text)
        value[key] = list(dict.fromkeys(references))
        value[destination] = _merge_questions(value.get(destination) or [], descriptions)
        if invalid:
            raise ToolError(
                "FINAL_RESULT_REFERENCE_INVALID",
                f"{key} 包含不存在的编号 {invalid}；可用 result_id: {sorted(allowed)}",
            )
        if key == "supporting_results" and allowed and not value[key]:
            raise ToolError(
                "FINAL_SUPPORTING_RESULT_REQUIRED",
                f"supporting_results 必须至少引用一个实际结果；可用 result_id: {sorted(allowed)}",
            )


def _final_interpretation_constraints(state: CaseState) -> dict[str, Any]:
    """Summarize reference applicability without treating tool success as guidance."""

    explanation_by_result: dict[str, list[dict[str, Any]]] = {}
    for item in state.results:
        if item.get("tool") != "medgemma.explain" or item.get("status") != "COMPLETED":
            continue
        content = item.get("content") or {}
        for interpretation in content.get("reference_interpretations") or []:
            if not isinstance(interpretation, dict):
                continue
            result_id = str(interpretation.get("result_id") or "")
            status = str(interpretation.get("status") or "UNAVAILABLE").upper()
            if not result_id or status not in {"AVAILABLE", "PARTIAL", "UNAVAILABLE"}:
                continue
            explanation_by_result.setdefault(result_id, []).append({
                "medgemma_result_id": str(item.get("result_id") or ""),
                "status": status,
                "basis": str(interpretation.get("basis") or "NONE"),
                "summary": str(interpretation.get("summary") or ""),
            })

    status_rank = {"UNAVAILABLE": 0, "PARTIAL": 1, "AVAILABLE": 2}
    modalities: dict[str, Any] = {}
    for modality, tool in QUANTITATIVE_TOOL_BY_MODALITY.items():
        completed = [
            item for item in state.results
            if item.get("tool") == tool and item.get("status") == "COMPLETED"
        ]
        normative_ids = sorted({
            str(profile)
            for item in completed
            for profile in ((item.get("content") or {}).get("normative_profile_ids") or [])
            if str(profile).strip()
        })
        processing_profiles: set[str] = set()
        for item in completed:
            content = item.get("content") or {}
            profiles = list(content.get("suvr_profile_ids") or [])
            if not profiles and content.get("suvr_profile_id"):
                profiles = [content["suvr_profile_id"]]
            processing_profiles.update(str(profile) for profile in profiles if str(profile).strip())
        processing_ids = sorted(processing_profiles)
        explanations = [
            explanation
            for item in completed
            for explanation in explanation_by_result.get(str(item.get("result_id")), [])
        ]
        reference_status = "AVAILABLE" if normative_ids else max(
            (entry["status"] for entry in explanations),
            key=lambda status: status_rank[status],
            default="UNAVAILABLE",
        )
        modalities[modality] = {
            "measured_result_ids": [str(item["result_id"]) for item in completed],
            "measurement_available": bool(completed),
            "reference_interpretation_status": reference_status,
            "normative_profile_ids": normative_ids,
            "processing_reference_profile_ids": processing_ids,
            "medgemma_reference_interpretations": explanations,
        }
    return {
        "general": (
            "Processing/reference-region profiles describe how measurements were produced and do not by themselves "
            "establish normality, abnormality, positivity, or negativity. AVAILABLE reference interpretation may "
            "support a qualitative claim within its stated applicability; PARTIAL supports only a qualified provisional "
            "interpretation; UNAVAILABLE supports raw values, units, reference region, QC, and an indeterminate status."
        ),
        "modalities": modalities,
    }


def _validate_final_interpretation(value: dict[str, Any]) -> None:
    if value.get("clinical_stage") != value.get("final_class"):
        raise ToolError(
            "FINAL_CLINICAL_CLASS_MISMATCH",
            "final_class 和 clinical_stage 必须表示同一个 AD/MCI/CN 临床阶段；病因判断应写入 etiologic_impression",
        )


def _failed_step_records(state: CaseState) -> list[dict[str, Any]]:
    history_by_result = {
        str(item.get("result_id")): (index, item)
        for index, item in enumerate(state.history) if item.get("result_id")
    }
    records: list[dict[str, Any]] = []
    for result in state.results:
        if result.get("status") != "FAILED":
            continue
        failed_index, failed_history = history_by_result.get(str(result["result_id"]), (-1, {}))
        signature = _action_signature(failed_history) if failed_history.get("tool") else None
        recovered_by = None
        if signature:
            for later in state.history[failed_index + 1:]:
                if later.get("status") == "COMPLETED" and later.get("tool") and _action_signature(later) == signature:
                    recovered_by = later.get("result_id")
                    break
        content = result.get("content") or {}
        records.append({
            "result_id": result["result_id"],
            "tool": result["tool"],
            "code": content.get("error_code"),
            "message": content.get("message"),
            "recovery_status": "RECOVERED" if recovered_by else "UNRESOLVED",
            "recovered_by_result_id": recovered_by,
        })
    return records


def _register_derived_files(state: CaseState, result: dict[str, Any], content: dict[str, Any]) -> None:
    candidates = list(content.get("derived_files") or [])
    if content.get("output_path"):
        candidates.append({"path": content["output_path"], "purpose": content.get("mode") or "rendered view"})
    modality = str(content.get("modality") or _infer_modality(state, result.get("inputs") or []))
    file_ids = []
    for item in candidates:
        path = Path(str(item.get("path") or ""))
        if not path.is_file():
            continue
        file_ids.append(state.add_file(
            path, modality=modality, source_kind="DERIVED", purpose=str(item.get("purpose") or "派生影像"),
            space=item.get("space"), parent_ids=list(result.get("inputs") or []),
        ))
    if file_ids:
        content["file_ids"] = file_ids


def _persist_measurements(case_dir: Path, result: dict[str, Any]) -> None:
    rows = (result.get("content") or {}).get("all_measurements") or (result.get("content") or {}).get("measurements")
    if not isinstance(rows, list) or not rows:
        return
    write_json(case_dir / "measurements" / f"{result['result_id']}.json", {"measurements": rows})
    fields = [
        "region", "source_region", "label_id", "component_label_ids", "component_regions",
        "aggregation", "voxel_count", "laterality", "metric", "value", "unit", "qc",
    ]
    with (case_dir / "measurements" / f"{result['result_id']}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _planner_schema(max_actions: int) -> dict[str, Any]:
    return {
        "type": "object", "additionalProperties": False,
        "required": ["assessment", "open_questions", "decision", "actions", "stop_reason"],
        "properties": {
            "assessment": {"type": "string", "maxLength": 2400},
            "open_questions": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 800}},
            "decision": {"enum": ["ACT", "FINISH"]},
            "actions": {"type": "array", "maxItems": max_actions, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["tool", "question", "inputs", "parameters", "reason"],
                "properties": {
                    "tool": {"type": "string", "maxLength": 80},
                    "question": {"type": "string", "minLength": 1, "maxLength": 1200},
                    "inputs": {"type": "array", "maxItems": 32, "items": {"type": "string", "maxLength": 80}},
                    "parameters": {"type": "object"},
                    "reason": {"type": "string", "maxLength": 1200},
                },
            }},
            "stop_reason": {"type": "string", "maxLength": 1600},
        },
    }


def _hulu_schema() -> dict[str, Any]:
    return {
        "type": "object", "additionalProperties": False,
        "required": ["answer", "findings", "observations", "used_inputs", "limitations"],
        "properties": {
            "answer": {"type": "string", "minLength": 1, "maxLength": 5000},
            "findings": {"type": "array", "minItems": 1, "maxItems": 64, "items": {"type": "string", "minLength": 1, "maxLength": 1000}},
            "observations": {
                "type": "array", "minItems": 1, "maxItems": 96,
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": [
                        "artifact_ref", "modality", "region", "laterality", "assessability",
                        "observation", "visual_evidence", "confidence", "qc_issues",
                    ],
                    "properties": {
                        "artifact_ref": {"type": "string", "minLength": 1, "maxLength": 640},
                        "modality": {"enum": list(IMAGING_MODALITIES)},
                        "region": {"type": "string", "minLength": 1, "maxLength": 800},
                        "laterality": {"enum": ["LEFT", "RIGHT", "BILATERAL", "MIDLINE", "NOT_APPLICABLE", "UNKNOWN"]},
                        "assessability": {"enum": ["ASSESSABLE", "PARTIAL", "NOT_ASSESSABLE"]},
                        "observation": {"type": "string", "minLength": 1, "maxLength": 1200},
                        "visual_evidence": {"type": "string", "minLength": 1, "maxLength": 1200},
                        "confidence": {"enum": ["HIGH", "MODERATE", "LOW"]},
                        "qc_issues": {"type": "array", "maxItems": 12, "items": {"type": "string", "minLength": 1, "maxLength": 400}},
                    },
                },
            },
            "used_inputs": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 1280}},
            "limitations": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 1000}},
        },
    }


def _render_report(result: dict[str, Any]) -> str:
    limitations = "\n".join(f"- {value}" for value in result.get("limitations") or []) or "- 无"
    support = ", ".join(result.get("supporting_results") or []) or "无"
    conflict = ", ".join(result.get("conflicting_results") or []) or "无"
    biomarkers = json.dumps(result.get("biomarker_summary") or {}, ensure_ascii=False, indent=2)
    metric_rows = result.get("evidence_metrics") or []
    if metric_rows:
        metrics = ["| 结果 | 模态 | 脑区/字段 | 指标 | 数值 | 单位 |", "|---|---|---|---|---:|---|"]
        metrics.extend(
            "| {result_id} | {modality} | {region} | {metric} | {value} | {unit} |".format(
                result_id=row.get("result_id") or "",
                modality=row.get("modality") or "",
                region=row.get("region") or "",
                metric=row.get("metric") or "",
                value=row.get("value") if row.get("value") is not None else "",
                unit=row.get("unit") or "",
            )
            for row in metric_rows
        )
        metric_table = "\n".join(metrics)
    else:
        metric_table = "本次没有产出可列示的结构化定量指标。"
    visual_rows = result.get("visual_observations") or []
    visual_review = "\n".join(
        "- [{result_id}] {modality} / {region} / {laterality} / {assessability} / {confidence}："
        "{observation}；可见依据：{visual_evidence}；QC：{qc}".format(
            result_id=row.get("result_id") or "",
            modality=row.get("modality") or "",
            region=row.get("region") or "",
            laterality=row.get("laterality") or "",
            assessability=row.get("assessability") or "",
            confidence=row.get("confidence") or "",
            observation=str(row.get("observation") or "").replace("\n", " "),
            visual_evidence=str(row.get("visual_evidence") or "").replace("\n", " "),
            qc="、".join(str(value) for value in row.get("qc_issues") or []) or "无",
        )
        for row in visual_rows
    ) or "本次没有获得满足逐输入、逐脑区契约的有效视觉观察。"
    failed_steps = result.get("failed_steps") or []
    execution_status = "\n".join(
        f"- {item.get('result_id')} / {item.get('tool')}："
        + (
            f"已由 {item.get('recovered_by_result_id')} 成功恢复。"
            if item.get("recovery_status") == "RECOVERED"
            else f"未恢复（{item.get('code') or 'UNKNOWN'}：{item.get('message') or '未提供原因'}）。"
        )
        for item in failed_steps
    ) or "- 未记录独立失败步骤。"
    return f"""# AD 辅助诊断报告

病例：{result['case_id']}  访视：{result.get('visit_id') or '未提供'}

## 综合诊断

{result['diagnostic_reason']}

## 暂定结论与依据

- 分类：{result['final_class']}
- 临床阶段：{result['clinical_stage']}
- 可信程度：{result['confidence']}
- 病因判断：{result['etiologic_impression']}
- 支持结果：{support}
- 冲突结果：{conflict}

## 生物标志物摘要

```json
{biomarkers}
```

## 定量指标补充

{metric_table}

## 影像视觉观察

{visual_review}

## 限制

{limitations}

## 执行与恢复

{execution_status}

运行状态：`{result['run_status']}`  停止原因：`{result['stop_reason']}`

本报告仅用于研究性临床决策支持，不构成临床确诊或治疗建议。
"""


def _model_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _model_safe(item) for key, item in value.items() if str(key).lower() not in {"path", "image_path", "output_path", "server_path"}}
    if isinstance(value, (list, tuple)):
        return [_model_safe(item) for item in value]
    return value


def _results_for_model(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for result in results:
        item = dict(result)
        content = dict(item.get("content") or {})
        if "all_measurements" in content:
            content["complete_measurement_count"] = len(content["all_measurements"])
            content.setdefault("available_regions", sorted({
                str(row.get("region"))
                for row in content["all_measurements"]
                if isinstance(row, dict) and row.get("region")
            }))
            content.pop("all_measurements", None)
        item["content"] = content
        values.append(item)
    return values


def _prefer_focused_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    focused_sources = {
        str((item.get("content") or {}).get("source_result_id"))
        for item in results
        if item.get("tool") == "results.read" and (item.get("content") or {}).get("source_result_id")
    }
    values: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in reversed(results):
        if str(item.get("result_id")) in focused_sources:
            continue
        content = item.get("content") or {}
        signature = json.dumps({
            "tool": item.get("tool"),
            "source_result_id": content.get("source_result_id"),
            "measurements": content.get("measurements"),
            "answer": content.get("answer"),
        }, ensure_ascii=False, sort_keys=True, default=str)
        if signature not in seen:
            seen.add(signature)
            values.append(item)
    return list(reversed(values))


def _report_measurements(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    seen: set[str] = set()
    focused_sources = {
        str((result.get("content") or {}).get("source_result_id"))
        for result in results if result.get("tool") == "results.read"
    }
    ordered = sorted(results, key=lambda item: (
        0 if item.get("tool") == "results.read" else
        1 if (item.get("content") or {}).get("requested_regions") else 2
    ))
    for result in ordered:
        if result.get("status") != "COMPLETED":
            continue
        content = result.get("content") or {}
        if (
            result.get("tool") in {"mri.analyze", "abeta.quantify", "fdg.quantify"}
            and str(result.get("result_id")) in focused_sources
            and not content.get("requested_regions")
        ):
            continue
        modality = content.get("modality") or (
            "CLINICAL_RECORD" if result.get("tool") == "clinical.read" else ""
        )
        facts = content.get("facts")
        if isinstance(facts, dict):
            for key, value in facts.items():
                signature = _evidence_key("fact", key, value)
                if signature not in seen and value not in (None, ""):
                    seen.add(signature)
                    values.append({
                        "result_id": result["result_id"], "modality": "CLINICAL_RECORD",
                        "region": key, "metric": "recorded_value", "value": value, "unit": "",
                    })
        rows = list(content.get("measurements") or [])
        if result.get("tool") in {"mri.analyze", "abeta.quantify", "fdg.quantify"} and not content.get("requested_regions"):
            rows = rows[:12]
        for row in rows:
            if not isinstance(row, dict) or row.get("value") is None:
                continue
            signature = _evidence_key(row.get("region"), row.get("metric"), row.get("value"), row.get("unit"))
            if signature in seen:
                continue
            seen.add(signature)
            values.append({
                "result_id": result["result_id"], "modality": modality,
                "region": row.get("region"), "metric": row.get("metric"),
                "value": row.get("value"), "unit": row.get("unit"),
            })
    return values[:48]


def _report_visual_observations(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for result in results:
        if result.get("tool") != "hulu.observe" or result.get("status") != "COMPLETED":
            continue
        for observation in (result.get("content") or {}).get("observations") or []:
            if not isinstance(observation, dict):
                continue
            values.append({
                "result_id": result.get("result_id"),
                "artifact_ref": observation.get("artifact_ref"),
                "modality": observation.get("modality"),
                "region": observation.get("region"),
                "laterality": observation.get("laterality"),
                "assessability": observation.get("assessability"),
                "observation": observation.get("observation"),
                "visual_evidence": observation.get("visual_evidence"),
                "confidence": observation.get("confidence"),
                "qc_issues": list(observation.get("qc_issues") or []),
            })
    return values


def _planner_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return _model_safe(manifest)


def _merge_questions(left: list[Any], right: list[Any]) -> list[str]:
    values: list[str] = []
    for value in [*left, *right]:
        text = str(value)
        if text and text not in values:
            values.append(text)
    return values


def _record_reflection_continue(
    state: CaseState,
    case_dir: Path,
    round_number: int,
    reflection: dict[str, Any],
) -> None:
    state.open_questions = _merge_questions(state.open_questions, reflection.get("unresolved_questions") or [])
    state.add_history({
        "round": round_number,
        "decision": "REFLECTION_CONTINUE",
        "status": "COMPLETED",
        "reason": reflection.get("reason"),
        "suggested_actions": reflection.get("suggested_actions") or [],
    }, case_dir / "history.jsonl")
    state.save(case_dir)


def _infer_modality(state: CaseState, refs: list[str]) -> str:
    for ref in refs:
        if ref.startswith("image_"):
            return str(state.file(ref)["modality"])
    return "UNKNOWN"


def _time_exhausted(started: float, maximum: Any) -> bool:
    return maximum is not None and time.monotonic() - started >= float(maximum)
