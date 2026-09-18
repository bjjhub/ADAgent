from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from src.case_state import CaseState
from src.domain import CaseSpec
from src.errors import ToolError
from src.image_views import render_image_view
from src.model_gateway import StructuredModelGateway


_KNOWN_MEASUREMENT_FIELDS = {
    "volume_ml", "volume_mm3", "mean_value", "suvr_value", "zscore_value",
    "cortical_thickness_mm", "intracranial_volume_ml", "whole_brain_volume_ml",
}


class DynamicToolAdapter:
    def __init__(
        self,
        project_root: Path,
        config: dict[str, Any],
        case: CaseSpec,
        case_output: Path,
        state: CaseState,
        model_gateway: StructuredModelGateway | None = None,
    ) -> None:
        self.project_root = project_root
        self.config = config
        self.case = case
        self.case_output = case_output
        self.state = state
        self.tool_config = config.get("tools", {})
        self.backend = str(self.tool_config.get("backend") or "remote_quantitative")
        self._raw: dict[str, dict[str, Any]] = {}
        self._command_bundle: dict[str, Any] | None = None
        self._remote_bundles: dict[str, dict[str, Any]] = {}
        self._model_gateway = model_gateway or StructuredModelGateway(config, case_output / "steps")

    def execute(self, tool: str, inputs: list[str], parameters: dict[str, Any]) -> dict[str, Any]:
        if tool == "clinical.read":
            return self._clinical_read(parameters)
        if tool == "results.read":
            return self._results_read(parameters)
        if tool == "roi.compare":
            return self._roi_compare(parameters)
        if tool == "image.render":
            return self._image_render(inputs, parameters)
        if tool == "mri.analyze":
            raw = self._mri(inputs, force=bool(parameters.get("force_rerun")))
            return self._quantitative_output(raw, "MRI", parameters.get("regions") or [])
        if tool in {"abeta.quantify", "fdg.quantify"}:
            modality = "ABETA_PET" if tool.startswith("abeta") else "FDG_PET"
            raw = self._pet_quantify(
                modality,
                inputs,
                reference_profile=parameters.get("reference_profile"),
                requested_regions=parameters.get("regions") or [],
                force=bool(parameters.get("force_rerun")),
            )
            return self._quantitative_output(raw, modality, parameters.get("regions") or [])
        if tool == "image.register":
            return self._register(
                str(parameters["moving"]),
                str(parameters["fixed"]),
                purpose=str(parameters.get("purpose") or ""),
                force=bool(parameters.get("force_rerun")),
            )
        raise ToolError("TOOL_NOT_IMPLEMENTED", f"工具尚未实现: {tool}")

    def _clinical_read(self, parameters: dict[str, Any]) -> dict[str, Any]:
        requested = [str(value) for value in parameters.get("fields") or self.state.clinical.keys()]
        facts = {key: self.state.clinical[key] for key in requested if key in self.state.clinical}
        missing = [key for key in requested if key not in self.state.clinical]
        return {"status": "PASS" if facts else "NOT_AVAILABLE", "facts": facts, "missing_fields": missing}

    def _results_read(self, parameters: dict[str, Any]) -> dict[str, Any]:
        source = self.state.result(str(parameters["result_id"]))
        if str(source.get("status") or "").upper() != "COMPLETED":
            source_content = source.get("content") or {}
            return {
                "status": "FAILED",
                "source_result_id": source["result_id"],
                "source_result_status": source.get("status"),
                "error_code": source_content.get("error_code") or "SOURCE_RESULT_FAILED",
                "message": source_content.get("message") or "源结果未成功，不能作为有效读取结果。",
                "limitations": source.get("limitations") or [],
            }
        content = dict(source.get("content") or {})
        regions = [str(value) for value in parameters.get("regions") or []]
        fields = [str(value) for value in parameters.get("fields") or []]
        facts = content.get("facts") if isinstance(content.get("facts"), dict) else {}
        selected_facts = {
            key: value for key, value in facts.items() if not fields or key in fields
        }
        if facts:
            content["facts"] = selected_facts
        rows = list(content.get("all_measurements") or content.get("measurements") or [])
        selected: list[dict[str, Any]] = []
        missing_regions: list[str] = []
        if isinstance(rows, list):
            selected, missing_regions = _select_measurements(rows, regions)
            metric_fields = {str(row.get("metric")) for row in rows if isinstance(row, dict) and row.get("metric")}
            requested_metrics = [field for field in fields if field in metric_fields or field in _KNOWN_MEASUREMENT_FIELDS]
            if requested_metrics:
                selected = [
                    row for row in selected
                    if any(_metric_matches(str(row.get("metric") or ""), field) for field in requested_metrics)
                    or any(row.get(field) is not None for field in requested_metrics)
                ]
            elif fields:
                selected = []
            content["complete_measurement_count"] = len(rows)
            content["measurements"] = selected
            content["requested_regions"] = regions
            content["missing_regions"] = missing_regions
            content.pop("all_measurements", None)
        if fields:
            preserve = {
                "modality", "measurements", "complete_measurement_count", "available_regions",
                "requested_regions", "missing_regions", "reference_region", "reference_mean",
                "reference_profile", "reference_profile_requested", "suvr_profile_id",
                "suvr_profile_ids", "normative_profile_ids", "analysis_run_id", "qc", "warnings",
                "execution_scope", "missing_metrics", "tracer", "reference_configuration",
                "processing_method", "produced_metrics", "unavailable_metrics",
                "facts",
            }
            top_level_fields = [field for field in fields if field not in _KNOWN_MEASUREMENT_FIELDS]
            content = {key: value for key, value in content.items() if key in preserve or key in top_level_fields}
        requested_metrics = [field for field in fields if field in _KNOWN_MEASUREMENT_FIELDS]
        present_metrics = {str(row.get("metric") or "") for row in selected}
        missing_fields = [
            field for field in fields
            if (field in _KNOWN_MEASUREMENT_FIELDS and not any(_metric_matches(metric, field) for metric in present_metrics))
            or (
                field not in _KNOWN_MEASUREMENT_FIELDS
                and (field not in content or content[field] in (None, "", [], {}))
                and (field not in selected_facts or selected_facts[field] in (None, "", [], {}))
            )
        ]
        content["requested_fields"] = fields
        content["missing_fields"] = missing_fields
        has_requested_data = bool(selected) or any(
            (field in content and content[field] not in (None, "", [], {}))
            or (field in selected_facts and selected_facts[field] not in (None, "", [], {}))
            for field in fields if field not in _KNOWN_MEASUREMENT_FIELDS
        )
        status = "PASS" if (has_requested_data or (not fields and (content or rows))) else "NOT_AVAILABLE"
        return {
            **content,
            "status": status,
            "source_result_id": source["result_id"],
            "source_result_status": source.get("status"),
        }

    def _roi_compare(self, parameters: dict[str, Any]) -> dict[str, Any]:
        source = self.state.result(str(parameters["result_id"]))
        source_content = source.get("content") or {}
        rows = source_content.get("all_measurements") or source_content.get("measurements") or []
        regions = [str(value).upper() for value in parameters["regions"]]
        metric = str(parameters["metric"])
        operands = []
        for region in regions:
            matches = [row for row in rows if str(row.get("region") or "").upper() == region and row.get("metric") == metric]
            if len(matches) != 1:
                raise ToolError("ROI_COMPARISON_OPERAND_MISSING", f"{region}/{metric} 无法在同一结果中唯一定位")
            operands.append(matches[0])
        units = {str(row.get("unit")) for row in operands}
        if len(units) != 1:
            raise ToolError("ROI_COMPARISON_UNIT_MISMATCH", "ROI 比较的单位不一致")
        left, right = (float(row["value"]) for row in operands)
        operation = str(parameters["comparison"])
        if operation == "RATIO":
            if right == 0:
                raise ToolError("ROI_COMPARISON_ZERO_DENOMINATOR", "ROI 比值分母为 0")
            value = left / right
            unit = "ratio"
        else:
            value = left - right
            unit = units.pop()
        return {
            "status": "PASS",
            "source_result_id": source["result_id"],
            "regions": regions,
            "metric": metric,
            "comparison": operation,
            "operands": operands,
            "value": value,
            "unit": unit,
            "medical_abnormality": None,
        }

    def _image_render(self, inputs: list[str], parameters: dict[str, Any]) -> dict[str, Any]:
        effective = dict(parameters)
        paths = [Path(self.state.file(value)["path"]) for value in inputs if value.startswith("image_")]
        rows: list[dict[str, Any]] = []
        result_id = parameters.get("result_id")
        if result_id:
            source_content = self.state.result(str(result_id)).get("content") or {}
            rows = list(source_content.get("all_measurements") or source_content.get("measurements") or [])
            if str(parameters.get("mode") or "") == "suvr_map":
                effective["reference_mean"] = source_content.get("reference_mean")
                effective["reference_region"] = source_content.get("reference_region")
                effective["reference_profile"] = (
                    source_content.get("suvr_profile_id") or source_content.get("reference_profile_requested")
                )
        output = self.case_output / "images" / f"view_{len(list((self.case_output / 'images').glob('*.png'))) + 1:03d}.png"
        rendered = render_image_view(
            mode=str(effective["mode"]),
            image_paths=paths,
            output_path=output,
            parameters=effective,
            result_rows=rows,
        )
        if result_id:
            rendered["source_result_id"] = str(result_id)
        return rendered

    def _mri(self, inputs: list[str], *, force: bool = False) -> dict[str, Any]:
        key = _raw_key("MRI", inputs, None)
        if not force and key in self._raw:
            return self._raw[key]
        if self.backend == "remote_quantitative":
            value = self._remote_modality(
                "MRI", inputs=inputs, operation="MRI_ANALYZE",
                reference_profile=None, requested_regions=[], force=force,
            )
        elif self.backend == "command_service":
            value = self._bundle_value("mri_structural_analysis")
        else:
            raise ToolError("TOOL_BACKEND_INVALID", f"不支持的定量后端: {self.backend}")
        self._raw[key] = value
        return value

    def _register(self, moving: str, fixed: str, *, purpose: str, force: bool = False) -> dict[str, Any]:
        moving_file = self.state.file(moving)
        fixed_file = self.state.file(fixed)
        modality = str(moving_file["modality"])
        refs = [moving, fixed]
        key = _raw_key(f"REGISTER:{modality}", refs, None)
        if not force and key in self._raw:
            return self._registration_output(self._raw[key], modality, moving=moving, fixed=fixed, purpose=purpose)
        if self.backend == "remote_quantitative":
            value = self._remote_registration(modality, inputs=refs, force=force)
            self._raw[key] = value
            return self._registration_output(value, modality, moving=moving, fixed=fixed, purpose=purpose)
        self._mri([fixed], force=False)
        if self.backend == "command_service":
            value = self._bundle_value("pet_mri_registration", modality)
        else:
            raise ToolError("TOOL_BACKEND_INVALID", f"不支持的定量后端: {self.backend}")
        self._raw[key] = value
        return self._registration_output(value, modality, moving=moving, fixed=fixed, purpose=purpose)

    def _pet_quantify(
        self,
        modality: str,
        inputs: list[str],
        *,
        reference_profile: Any,
        requested_regions: list[str],
        force: bool = False,
    ) -> dict[str, Any]:
        profile = _resolve_reference_profile(
            self.project_root,
            modality,
            reference_profile,
            self.state.clinical.get("abeta_tracer" if modality == "ABETA_PET" else "fdg_pet_tracer"),
        )
        key = _raw_key(modality, inputs, profile)
        if not force and key in self._raw:
            return self._raw[key]
        if self.backend == "remote_quantitative":
            value = self._remote_modality(
                modality,
                inputs=inputs,
                operation=f"{modality}_QUANTIFY",
                reference_profile=profile,
                requested_regions=requested_regions,
                force=force,
            )
            self._raw[key] = value
            return value
        mri_ref = next((ref for ref in inputs if self.state.file(ref)["modality"] == "MRI"), None)
        pet_ref = next((ref for ref in inputs if self.state.file(ref)["modality"] == modality), None)
        if not mri_ref or not pet_ref:
            raise ToolError("PET_QUANTIFY_INPUT_INVALID", f"{modality} 定量需要明确 MRI 和 PET 输入")
        self._mri([mri_ref], force=False)
        self._register(pet_ref, mri_ref, purpose="PET quantification", force=force)
        if self.backend == "command_service":
            value = self._bundle_value("pet_roi_quantification", modality)
        else:
            raise ToolError("TOOL_BACKEND_INVALID", f"不支持的定量后端: {self.backend}")
        self._raw[key] = value
        return value

    def _remote_run(
        self,
        *,
        inputs: list[str],
        operation: str,
        reference_profile: str | None,
        requested_regions: list[str],
        force: bool,
    ) -> dict[str, Any]:
        modality_paths = {
            str(self.state.file(ref)["modality"]): Path(str(self.state.file(ref)["path"]))
            for ref in inputs
        }
        cache_key = json.dumps({
            "inputs": sorted((modality, str(path.resolve())) for modality, path in modality_paths.items()),
            "operation": operation,
            "reference_profile": reference_profile,
            "requested_regions": sorted(str(value) for value in requested_regions),
        }, sort_keys=True)
        if cache_key in self._remote_bundles and not force:
            return self._remote_bundles[cache_key]
        bundle = self._model_gateway.run_quantitative_case(
            case_id=self.case.case_id,
            visit_id=self.case.visit_id,
            modality_paths=modality_paths,
            output_dir=self.case_output,
            operation=operation,
            reference_profile=reference_profile,
            requested_regions=requested_regions,
        )
        if force:
            self._raw.clear()
        self._remote_bundles[cache_key] = bundle
        return bundle

    def _remote_modality(
        self,
        modality: str,
        *,
        inputs: list[str],
        operation: str,
        reference_profile: str | None,
        requested_regions: list[str],
        force: bool,
    ) -> dict[str, Any]:
        bundle = self._remote_run(
            inputs=inputs, operation=operation, reference_profile=reference_profile,
            requested_regions=requested_regions, force=force,
        )
        pipeline = bundle.get("pipeline") or {}
        extracted = pipeline.get("extracted_features") or {}
        feature_key = {"MRI": "mri", "ABETA_PET": "abeta_pet", "FDG_PET": "fdg_pet"}[modality]
        feature = extracted.get(feature_key) or {}
        processing = extracted.get("processing") or {}
        metrics = (processing.get("metrics") or {}).get(modality) or {}
        registration = (processing.get("registered_modalities") or {}).get(modality) or {}
        provenance = pipeline.get("provenance") or {}
        warnings = _modality_warnings(pipeline.get("warnings") or [], modality)
        qc = pipeline.get("qc_summary") or {}
        rows = list(feature.get("roi_rows") or [])
        status = "PASS" if rows and not any(item.get("severity") == "ERROR" for item in warnings) else "REVIEW_REQUIRED"
        return {
            "status": status,
            "modality": modality,
            "analysis_run_id": bundle.get("analysis_run_id"),
            "roi_measurements": rows,
            "qc": qc,
            "warnings": warnings,
            "reference_region": metrics.get("reference_region_label_ids"),
            "reference_mean": _reference_mean(rows, metrics),
            "suvr_profile_id": metrics.get("suvr_profile_id"),
            "suvr_profile_ids": [metrics["suvr_profile_id"]] if metrics.get("suvr_profile_id") else [],
            "normative_profile_ids": [metrics["normative_profile_id"]] if metrics.get("normative_profile_id") else [],
            "reference_profile_requested": reference_profile,
            "tracer": self.state.clinical.get("abeta_tracer" if modality == "ABETA_PET" else "fdg_pet_tracer"),
            "reference_configuration": metrics,
            "processing_method": {
                "engine": provenance.get("engine"),
                "engine_version": provenance.get("engine_version"),
                "registration": registration,
                "frame_policy": metrics.get("frame_policy"),
                "atlas_version": metrics.get("atlas_version"),
            },
            "execution_scope": bundle.get("execution_scope"),
            "derived_files": _remote_artifacts(bundle, modality),
        }

    def _remote_registration(self, modality: str, *, inputs: list[str], force: bool) -> dict[str, Any]:
        bundle = self._remote_run(
            inputs=inputs, operation="IMAGE_REGISTER", reference_profile=None,
            requested_regions=[], force=force,
        )
        pipeline = bundle.get("pipeline") or {}
        processing = (pipeline.get("extracted_features") or {}).get("processing") or {}
        registration = (processing.get("registered_modalities") or {}).get(modality) or {}
        artifacts = [
            row for row in _remote_artifacts(bundle, modality)
            if any(token in str(row.get("purpose") or "").upper() for token in ("REGISTRATION", "REGISTERED", "TRANSFORM"))
        ]
        manifest = next((self._read_json_artifact(row) for row in artifacts if "MANIFEST" in str(row.get("purpose") or "").upper()), None)
        qc = registration.get("registration_qc") or registration
        return {
            "status": "PASS" if str(registration.get("status") or qc.get("status")) == "PASS" else "REVIEW_REQUIRED",
            "modality": modality,
            "analysis_run_id": bundle.get("analysis_run_id"),
            "registration_qc": qc,
            "derived_files": artifacts,
            "transform_manifest": manifest,
            "execution_scope": bundle.get("execution_scope"),
        }

    @staticmethod
    def _read_json_artifact(item: dict[str, Any]) -> dict[str, Any] | None:
        path = Path(str(item.get("path") or ""))
        if not path.is_file() or path.suffix.lower() != ".json":
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def _quantitative_output(self, raw: dict[str, Any], modality: str, regions: list[str]) -> dict[str, Any]:
        rows = _normalize_measurements(
            raw.get("roi_measurements") or [],
            modality,
            self.config.get("regions", {}),
        )
        selected, missing = _select_measurements(rows, regions)
        derived_files = raw.get("derived_files")
        produced_metrics = sorted({str(row.get("metric")) for row in rows if row.get("metric")})
        unavailable_metrics = []
        if modality == "MRI":
            expected = {
                "whole_brain_volume_ml": "当前分割结果未提供可直接使用的全脑实质体积",
                "intracranial_volume_ml": "当前 ROI 产物未提供颅内容积",
                "cortical_thickness_mm": "当前 ROI 产物未提供皮层厚度",
            }
            unavailable_metrics = [
                {"metric": metric, "reason": reason}
                for metric, reason in expected.items() if metric not in produced_metrics
            ]
        return {
            "status": str(raw.get("status") or "PASS"),
            "modality": modality,
            "measurements": selected,
            "all_measurements": rows,
            "available_regions": sorted({row["region"] for row in rows}),
            "requested_regions": list(regions),
            "missing_regions": missing,
            "produced_metrics": produced_metrics,
            "unavailable_metrics": unavailable_metrics,
            "reference_region": raw.get("reference_region"),
            "reference_mean": raw.get("reference_mean"),
            "suvr_profile_id": raw.get("suvr_profile_id"),
            "suvr_profile_ids": raw.get("suvr_profile_ids") or [],
            "normative_profile_ids": raw.get("normative_profile_ids") or [],
            "reference_profile_requested": raw.get("reference_profile_requested"),
            "tracer": raw.get("tracer"),
            "reference_configuration": raw.get("reference_configuration"),
            "processing_method": raw.get("processing_method"),
            "analysis_run_id": raw.get("analysis_run_id"),
            "execution_scope": raw.get("execution_scope"),
            "qc": raw.get("qc") or raw.get("registration_qc"),
            "warnings": raw.get("warnings") or [],
            "derived_files": [dict(item) for item in derived_files] if isinstance(derived_files, list) else _collect_files(raw),
        }

    @staticmethod
    def _registration_output(
        raw: dict[str, Any],
        modality: str,
        *,
        moving: str,
        fixed: str,
        purpose: str,
    ) -> dict[str, Any]:
        derived_files = raw.get("derived_files")
        return {
            "status": str(raw.get("status") or "PASS"),
            "modality": modality,
            "registration_qc": raw.get("registration_qc") or raw.get("qc"),
            "derived_files": [dict(item) for item in derived_files] if isinstance(derived_files, list) else _collect_files(raw),
            "transform_manifest": raw.get("transform_manifest"),
            "moving": moving,
            "fixed": fixed,
            "purpose": purpose,
            "execution_scope": raw.get("execution_scope"),
        }

    def _bundle_value(self, group: str, modality: str | None = None) -> dict[str, Any]:
        bundle = self._load_command_bundle()
        value: Any = (bundle.get("results") or bundle).get(group)
        if modality and isinstance(value, dict):
            value = value.get(modality)
        if not isinstance(value, dict):
            raise ToolError("COMMAND_RESULT_MISSING", f"外部结果缺少 {group}/{modality or ''}")
        return value

    def _load_command_bundle(self) -> dict[str, Any]:
        if self._command_bundle is not None:
            return self._command_bundle
        service = self.tool_config.get("command_service", {})
        output_path = self.case_output / "external_tool_bundle.json"
        values = {
            "case_id": self.case.case_id,
            "visit_id": self.case.visit_id or "",
            "mri_path": str(self.case.mri_path or ""),
            "abeta_pet_path": str(self.case.abeta_pet_path or ""),
            "fdg_pet_path": str(self.case.fdg_pet_path or ""),
            "output_path": str(output_path),
        }
        command = [str(value).format(**values) for value in service.get("command") or []]
        if not command:
            raise ToolError("COMMAND_NOT_CONFIGURED", "command_service.command 为空")
        completed = subprocess.run(command, check=False, capture_output=True, text=True, shell=False, timeout=float(service.get("timeout_seconds", 18000)))
        if completed.returncode != 0 or not output_path.is_file():
            raise ToolError("COMMAND_SERVICE_FAILED", f"影像计算服务失败: {completed.stderr[-1200:]}")
        self._command_bundle = json.loads(output_path.read_text(encoding="utf-8"))
        return self._command_bundle


def _normalize_measurements(rows: list[dict[str, Any]], modality: str, region_config: dict[str, Any]) -> list[dict[str, Any]]:
    aliases = region_config.get("aliases", {})
    alias_map = {
        str(alias).upper().replace("-", "_"): str(canonical)
        for canonical, values in aliases.items()
        for alias in [canonical, *(values or [])]
    }
    normalized: list[dict[str, Any]] = []
    for row in rows:
        source_region = str(row.get("canonical_name") or row.get("region_name") or row.get("region") or "UNKNOWN")
        normalized_source = source_region.upper().replace("-", "_")
        region = alias_map.get(normalized_source, normalized_source)
        laterality = "LEFT" if region.startswith(("LEFT_", "CTX_LH_", "LH_")) else "RIGHT" if region.startswith(("RIGHT_", "CTX_RH_", "RH_")) else "BILATERAL_OR_MIDLINE"
        metrics = (
            (("volume_mm3", "mm3"), ("volume_ml", "mL"))
            if modality == "MRI"
            else (("pet_mean", "native uptake"), ("mean_value", "native uptake"), ("suvr_value", "ratio"), ("zscore_value", "z-score"))
        )
        for key, unit in metrics:
            value = row.get(key)
            if value is None and key == "volume_ml" and row.get("volume_mm3") is not None:
                value = float(row["volume_mm3"]) / 1000.0
            if value is None:
                continue
            metric = "mean_value" if key == "pet_mean" else key
            normalized.append({
                "region": region,
                "source_region": row.get("region_name") or source_region,
                "label_id": _first_defined(row, "label_id", "region_id", "segmentation_label", "roi_id"),
                "voxel_count": row.get("voxel_count"),
                "laterality": laterality,
                "metric": metric,
                "value": float(value),
                "unit": unit,
                "qc": row.get("qc_status"),
            })
    _append_composite_measurements(normalized, region_config.get("composites", {}))
    if modality == "MRI":
        _append_whole_brain_measurement(normalized)
        _append_intracranial_volume_measurement(normalized)
    return normalized


def _raw_key(kind: str, inputs: list[str], reference_profile: str | None) -> str:
    return json.dumps({
        "kind": kind,
        "inputs": sorted(str(value) for value in inputs),
        "reference_profile": reference_profile,
    }, sort_keys=True)


def _resolve_reference_profile(
    project_root: Path,
    modality: str,
    requested: Any,
    tracer: Any,
) -> str | None:
    """Pass the deployed profile id while accepting the tracer/short names used by Planner."""
    value = str(requested).strip() if requested else ""
    profiles_path = project_root / "server" / "remote_runtime" / "quantitative_profiles.json"
    try:
        profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
        configured = profiles.get("suvr_reference_profiles") or {}
    except (OSError, ValueError):
        configured = {}
    entry = configured.get(modality) if isinstance(configured, dict) else None
    default_id = str(entry.get("reference_profile_id") or modality) if isinstance(entry, dict) else None
    known_ids = {
        str(item.get("reference_profile_id") or key)
        for key, item in (configured.items() if isinstance(configured, dict) else [])
        if isinstance(item, dict)
    }
    if value in known_ids:
        return value
    normalized = value.casefold().replace("_", "-").replace(" ", "")
    tracer_name = str(tracer or "").casefold().replace("_", "-").replace(" ", "")
    aliases = {
        "cerebellum", "whole-cerebellum", "wholecerebellum", "suvr-cerebellum",
        "18f-av45", "av45", "amyloid", "abeta", "18f-fdg", "18f-fluorodeoxyglucose",
        "fluorodeoxyglucose", "fdg",
    }
    if default_id and (normalized in aliases or (tracer_name and normalized == tracer_name)):
        return default_id
    return value or None


def _select_measurements(rows: list[dict[str, Any]], regions: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    if not regions:
        return list(rows), []
    selected = [
        row for row in rows
        if any(_region_matches(str(row.get("region") or ""), requested) for requested in regions)
    ]
    missing = sorted({
        str(requested).upper()
        for requested in regions
        if not any(_region_matches(str(row.get("region") or ""), requested) for row in rows)
    })
    return selected, missing


def _region_matches(available: str, requested: str) -> bool:
    available_name = available.upper().replace("-", "_")
    requested_name = requested.upper().replace("-", "_")
    available_name = _normalize_laterality_name(available_name)
    requested_name = _normalize_laterality_name(requested_name)

    for word, ordinal in (("THIRD", "3RD"), ("FOURTH", "4TH")):
        available_name = available_name.replace(word, ordinal)
        requested_name = requested_name.replace(word, ordinal)
    for suffix in ("_CORTEX", "_GYRUS", "_AREA"):
        if available_name.endswith(suffix):
            available_name = available_name[:-len(suffix)]
        if requested_name.endswith(suffix):
            requested_name = requested_name[:-len(suffix)]
    if available_name == requested_name or available_name.replace("_", "") == requested_name.replace("_", ""):
        return True

    lateral_prefixes = ("LEFT_", "RIGHT_")
    if requested_name.startswith(lateral_prefixes):
        return False

    def base_name(value: str) -> str:
        for prefix in lateral_prefixes:
            if value.startswith(prefix):
                value = value[len(prefix):]
                break
        return value

    available_base = base_name(available_name)
    requested_base = base_name(requested_name)
    return available_base == requested_base or available_base.replace("_", "") == requested_base.replace("_", "")


def _normalize_laterality_name(value: str) -> str:
    for suffix, prefix in (("_LEFT", "LEFT_"), ("_RIGHT", "RIGHT_")):
        if value.endswith(suffix) and not value.startswith(prefix):
            value = prefix + value[:-len(suffix)]
            break
    for source, target in (("CTX_LH_", "LEFT_"), ("LH_", "LEFT_"), ("CTX_RH_", "RIGHT_"), ("RH_", "RIGHT_")):
        if value.startswith(source):
            return target + value[len(source):]
    return value


def _metric_matches(actual: str, requested: str) -> bool:
    if actual == requested:
        return True
    return requested == "volume_ml" and actual in {"whole_brain_volume_ml", "intracranial_volume_ml"}


def _append_composite_measurements(rows: list[dict[str, Any]], composites: dict[str, Any]) -> None:
    for composite_name, definition in composites.items():
        components = [str(value).upper() for value in (definition or {}).get("labels") or []]
        if not components:
            continue
        metrics = sorted({str(row["metric"]) for row in rows if str(row.get("region") or "").upper() in components})
        for metric in metrics:
            operands = []
            for component in components:
                matches = [
                    row for row in rows
                    if str(row.get("region") or "").upper() == component and row.get("metric") == metric
                ]
                if len(matches) != 1:
                    operands = []
                    break
                operands.append(matches[0])
            if not operands:
                continue
            units = {str(row.get("unit")) for row in operands}
            if len(units) != 1:
                continue
            if metric.startswith("volume_"):
                value = sum(float(row["value"]) for row in operands)
                aggregation = "SUM"
            else:
                weights = [float(row.get("voxel_count") or 0) for row in operands]
                if any(weight <= 0 for weight in weights):
                    continue
                value = sum(float(row["value"]) * weight for row, weight in zip(operands, weights)) / sum(weights)
                aggregation = "VOXEL_WEIGHTED_MEAN"
            label_ids = [int(row["label_id"]) for row in operands if row.get("label_id") is not None]
            rows.append({
                "region": str(composite_name),
                "source_region": "+".join(components),
                "label_id": None,
                "component_label_ids": label_ids,
                "voxel_count": sum(float(row.get("voxel_count") or 0) for row in operands),
                "laterality": "LEFT" if str(composite_name).upper().startswith("LEFT_") else "RIGHT" if str(composite_name).upper().startswith("RIGHT_") else "BILATERAL_OR_MIDLINE",
                "metric": metric,
                "value": value,
                "unit": units.pop(),
                "aggregation": aggregation,
                "component_regions": components,
                "qc": "PASS" if all(str(row.get("qc") or "").upper() == "PASS" for row in operands) else "REVIEW_REQUIRED",
            })


def _append_whole_brain_measurement(rows: list[dict[str, Any]]) -> None:
    """Expose a reproducible tissue total from unique MRI segmentation labels."""
    if any(str(row.get("region") or "").upper() == "WHOLE_BRAIN" for row in rows):
        return
    excluded = {
        "LEFT_LATERAL_VENTRICLE", "RIGHT_LATERAL_VENTRICLE", "LEFT_INF_LAT_VENT", "RIGHT_INF_LAT_VENT",
        "3RD_VENTRICLE", "4TH_VENTRICLE", "CSF", "LEFT_CHOROID_PLEXUS", "RIGHT_CHOROID_PLEXUS",
        "WM_HYPOINTENSITIES",
    }
    candidates = [
        row for row in rows
        if row.get("metric") == "volume_ml"
        and not row.get("aggregation")
        and str(row.get("region") or "").upper() not in excluded
        and row.get("label_id") is not None
    ]
    unique: dict[str, dict[str, Any]] = {}
    for row in candidates:
        label = str(row.get("label_id"))
        if label in unique:
            return
        unique[label] = row
    if not unique:
        return
    rows.append({
        "region": "WHOLE_BRAIN",
        "source_region": "unique parenchymal MRI ROI labels",
        "label_id": None,
        "component_label_ids": sorted(unique),
        "voxel_count": sum(float(row.get("voxel_count") or 0) for row in unique.values()),
        "laterality": "BILATERAL_OR_MIDLINE",
        "metric": "whole_brain_volume_ml",
        "value": sum(float(row["value"]) for row in unique.values()),
        "unit": "mL",
        "aggregation": "UNIQUE_ATOMIC_ROI_SUM",
        "component_regions": sorted(str(row.get("region")) for row in unique.values()),
        "qc": "PASS" if all(str(row.get("qc") or "").upper() == "PASS" for row in unique.values()) else "REVIEW_REQUIRED",
    })


def _append_intracranial_volume_measurement(rows: list[dict[str, Any]]) -> None:
    """Sum every unique atomic MRI ROI volume, as required by the workflow."""
    if any(row.get("metric") == "intracranial_volume_ml" for row in rows):
        return
    atomic = {
        str(row["label_id"]): row
        for row in rows
        if row.get("metric") == "volume_ml"
        and row.get("label_id") is not None
        and not row.get("aggregation")
    }
    if not atomic:
        return
    rows.append({
        "region": "INTRACRANIAL",
        "source_region": "all unique atomic MRI ROI labels",
        "label_id": None,
        "component_label_ids": sorted((row["label_id"] for row in atomic.values()), key=str),
        "voxel_count": sum(float(row.get("voxel_count") or 0) for row in atomic.values()),
        "laterality": "BILATERAL_OR_MIDLINE",
        "metric": "intracranial_volume_ml",
        "value": sum(float(row["value"]) for row in atomic.values()),
        "unit": "mL",
        "aggregation": "UNIQUE_ATOMIC_ROI_SUM",
        "component_regions": sorted(str(row.get("region")) for row in atomic.values()),
        "qc": "PASS" if all(str(row.get("qc") or "").upper() == "PASS" for row in atomic.values()) else "REVIEW_REQUIRED",
    })


def _reference_mean(rows: list[dict[str, Any]], metrics: dict[str, Any]) -> float | None:
    explicit = next((row.get("reference_mean") for row in rows if row.get("reference_mean") is not None), None)
    if explicit is not None:
        return float(explicit)
    if metrics.get("reference_mean") is not None:
        return float(metrics["reference_mean"])

    reference_labels = {str(value) for value in metrics.get("reference_region_label_ids") or []}
    reference_rows = [
        row for row in rows
        if str(_first_defined(row, "label_id", "region_id", "segmentation_label", "roi_id")) in reference_labels
        and _first_defined(row, "pet_mean", "mean_value") is not None
        and float(row.get("voxel_count") or 0) > 0
    ]
    if reference_rows:
        total_weight = sum(float(row["voxel_count"]) for row in reference_rows)
        return sum(float(_first_defined(row, "pet_mean", "mean_value")) * float(row["voxel_count"]) for row in reference_rows) / total_weight

    for row in rows:
        mean_value = _first_defined(row, "pet_mean", "mean_value")
        suvr_value = row.get("suvr_value")
        if mean_value is not None and suvr_value not in (None, 0):
            return float(mean_value) / float(suvr_value)
    return None


def _first_defined(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def _remote_artifacts(bundle: dict[str, Any], modality: str) -> list[dict[str, Any]]:
    prefix = {"MRI": "mri_", "ABETA_PET": "abeta_pet_", "FDG_PET": "fdg_pet_"}[modality]
    return [
        item for item in bundle.get("artifacts") or []
        if str(item.get("purpose") or "").lower().startswith(prefix)
    ]


def _modality_warnings(values: list[Any], modality: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            continue
        warning_modality = str(value.get("modality") or "").upper()
        code = str(value.get("code") or "").upper()
        if warning_modality in {"", modality} and not (code.startswith("MISSING_") and modality not in code):
            result.append(dict(value))
    return result


def _collect_files(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def visit(item: Any, key: str = "derived") -> None:
        if isinstance(item, dict):
            for child_key, child in item.items():
                visit(child, str(child_key))
        elif isinstance(item, list):
            for child in item:
                visit(child, key)
        elif isinstance(item, str) and item.lower().endswith((".nii", ".nii.gz", ".png", ".jpg", ".jpeg")) and item not in seen:
            seen.add(item)
            found.append({"path": item, "purpose": key})

    visit(value)
    return found
