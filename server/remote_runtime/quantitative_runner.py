"""Adapter around the Workbench imaging engine already installed on the GPU node."""

from __future__ import annotations

import importlib
import json
import mimetypes
import re
import secrets
import sys
from pathlib import Path
from typing import Any, Mapping

from remote_runtime.config import RemoteRuntimeConfig


class QuantitativeRuntimeError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


REQUEST_ID = re.compile(r"^REQ_[A-Za-z0-9_-]{16,96}$")
ARTIFACT_ID = re.compile(r"^artifact_[A-Za-z0-9_-]{24,96}$")


def run_quantitative_pipeline(
    *,
    runtime_config: RemoteRuntimeConfig,
    request_id: str,
    case_id: str,
    visit_id: str | None,
    inputs: Mapping[str, Path],
    operation: str = "FULL_CASE",
    reference_profile: str | None = None,
    requested_regions: list[str] | None = None,
) -> dict[str, Any]:
    if not REQUEST_ID.fullmatch(request_id):
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_REQUEST_ID_INVALID")
    engine_module = _load_engine(runtime_config)
    output_root = Path(runtime_config.artifact_root) / request_id
    output_root.mkdir(parents=True, exist_ok=False, mode=0o700)
    profiles = _load_profiles(runtime_config.quantitative_profiles_path)
    configured_profiles = profiles.get("suvr_reference_profiles") or {}
    reference_profile = _resolve_reference_profile(reference_profile, configured_profiles, inputs)
    if reference_profile and not any(
        str(value.get("reference_profile_id") or key) == reference_profile
        for key, value in configured_profiles.items() if isinstance(value, Mapping)
    ):
        raise QuantitativeRuntimeError("REMOTE_REFERENCE_PROFILE_NOT_FOUND")
    engine_config = engine_module.ImagingEngineConfig(
        roi95_mapping_path=runtime_config.quantitative_roi95_mapping_path,
        execute_external_tools=True,
        allow_builtin_fallback=False,
        fastsurfer_container_image=runtime_config.quantitative_fastsurfer_image,
        fastsurfer_device=runtime_config.quantitative_fastsurfer_device,
        fastsurfer_threads=runtime_config.quantitative_fastsurfer_threads,
        fastsurfer_container_user=runtime_config.quantitative_fastsurfer_container_user,
        freesurfer_license_path=runtime_config.quantitative_freesurfer_license_path,
        ants_container_image=runtime_config.quantitative_ants_image,
        max_runtime_seconds=runtime_config.quantitative_timeout_seconds,
        suvr_reference_profiles=profiles.get("suvr_reference_profiles") or None,
        normative_profiles=profiles.get("normative_profiles") or None,
        suvr_reference_profile_id=reference_profile,
    )
    bundle = engine_module.ImagingInputBundle(
        case_id=case_id,
        mri_path=str(inputs.get("MRI") or "") or None,
        abeta_pet_path=str(inputs.get("ABETA_PET") or "") or None,
        fdg_pet_path=str(inputs.get("FDG_PET") or "") or None,
        output_dir=str(output_root),
    )
    result = engine_module.run_imaging_case(bundle, engine_config).to_dict()
    if str((result.get("qc_summary") or {}).get("overall_status") or "").upper() == "FAIL":
        warning = next(
            (
                item for item in result.get("warnings") or []
                if isinstance(item, Mapping) and str(item.get("severity") or "").upper() == "ERROR"
            ),
            {},
        )
        code = str(warning.get("code") or "REMOTE_QUANTITATIVE_PIPELINE_FAILED").upper()
        raise QuantitativeRuntimeError(code if code.replace("_", "").isalnum() else "REMOTE_QUANTITATIVE_PIPELINE_FAILED")
    artifacts = _collect_artifacts(result, output_root)
    manifest = {
        "request_id": request_id,
        "case_id": case_id,
        "visit_id": visit_id,
        "artifacts": artifacts,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    return {
        "case_id": case_id,
        "visit_id": visit_id,
        "analysis_run_id": request_id,
        "pipeline": _sanitize_paths(result, {item["server_path"]: item["artifact_id"] for item in artifacts}),
        "artifacts": [{key: value for key, value in item.items() if key != "server_path"} for item in artifacts],
        "execution_scope": {
            "requested_operation": operation,
            "input_modalities": sorted(inputs),
            "input_modality_scope_applied": True,
            "reference_profile_requested": reference_profile,
            "reference_profile_applied": bool(reference_profile),
            "requested_regions": list(requested_regions or []),
            "operation_stage_scope_applied": False,
            "requested_regions_scope_applied": False,
            "limitation": (
                "部署 engine 仅公开病例级 run_imaging_case；所选输入和参考配置已应用，"
                "但不能只执行单一阶段或按脑区裁剪计算，也不能跨作业注入既有 FastSurfer 产物。"
            ),
        },
    }


def _resolve_reference_profile(
    requested: str | None,
    configured_profiles: Mapping[str, Any],
    inputs: Mapping[str, Path],
) -> str | None:
    value = str(requested or "").strip()
    if not value:
        return None
    known = {
        str(item.get("reference_profile_id") or key)
        for key, item in configured_profiles.items()
        if isinstance(item, Mapping)
    }
    if value in known:
        return value
    modality = "ABETA_PET" if "ABETA_PET" in inputs else "FDG_PET"
    profile = configured_profiles.get(modality)
    default_id = str(profile.get("reference_profile_id") or "") if isinstance(profile, Mapping) else ""
    normalized = value.casefold().replace("_", "-").replace(" ", "")
    if default_id and normalized in {
        "cerebellum", "whole-cerebellum", "wholecerebellum", "suvr-cerebellum",
        "18f-av45", "av45", "amyloid", "abeta", "18f-fdg", "18f-fluorodeoxyglucose",
        "fluorodeoxyglucose", "fdg",
    }:
        return default_id
    return value


def resolve_quantitative_artifact(
    artifact_root: Path,
    request_id: str,
    artifact_id: str,
) -> tuple[Path, dict[str, Any]]:
    if not REQUEST_ID.fullmatch(request_id) or not ARTIFACT_ID.fullmatch(artifact_id):
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_ARTIFACT_ID_INVALID")
    run_root = (artifact_root / request_id).resolve()
    manifest_path = run_root / "manifest.json"
    if not manifest_path.is_file():
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_ARTIFACT_NOT_FOUND")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next((row for row in manifest.get("artifacts") or [] if row.get("artifact_id") == artifact_id), None)
    if not isinstance(item, dict):
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_ARTIFACT_NOT_FOUND")
    path = Path(str(item.get("server_path") or "")).resolve()
    try:
        path.relative_to(run_root)
    except ValueError as exc:
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_ARTIFACT_PATH_UNSAFE") from exc
    if not path.is_file() or path.stat().st_size != int(item.get("size_bytes") or -1):
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_ARTIFACT_INTEGRITY_ERROR")
    return path, item


def _load_engine(config: RemoteRuntimeConfig) -> Any:
    package_root = Path(config.quantitative_package_root).resolve()
    if not (package_root / "ad_multimodal_imaging" / "api" / "engine.py").is_file():
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_PACKAGE_NOT_FOUND")
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    try:
        return importlib.import_module("ad_multimodal_imaging.api.engine")
    except Exception as exc:
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_PACKAGE_IMPORT_FAILED") from exc


def _load_profiles(raw_path: str) -> dict[str, Any]:
    path = Path(raw_path)
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QuantitativeRuntimeError("REMOTE_QUANTITATIVE_PROFILES_INVALID") from exc
    return value if isinstance(value, dict) else {}


def _collect_artifacts(result: Mapping[str, Any], output_root: Path) -> list[dict[str, Any]]:
    processing = result.get("extracted_features", {}).get("processing", {})
    outputs = processing.get("outputs", {}) if isinstance(processing, Mapping) else {}
    artifacts: list[dict[str, Any]] = []
    for purpose, raw_path in outputs.items() if isinstance(outputs, Mapping) else ():
        if not isinstance(raw_path, str):
            continue
        path = Path(raw_path).resolve()
        try:
            path.relative_to(output_root.resolve())
        except ValueError:
            continue
        if not path.is_file():
            continue
        artifacts.append({
            "artifact_id": f"artifact_{secrets.token_urlsafe(24)}",
            "purpose": str(purpose),
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "modality": _modality_for_purpose(str(purpose)),
            "server_path": str(path),
        })
    return artifacts


def _sanitize_paths(value: Any, artifact_by_path: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize_paths(item, artifact_by_path) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_paths(item, artifact_by_path) for item in value]
    if isinstance(value, str):
        artifact_id = artifact_by_path.get(str(Path(value).resolve())) if Path(value).is_absolute() else None
        if artifact_id:
            return {"artifact_id": artifact_id}
        if Path(value).is_absolute():
            return "[server-path]"
    return value


def _modality_for_purpose(purpose: str) -> str:
    normalized = purpose.upper()
    if normalized.startswith("ABETA"):
        return "ABETA_PET"
    if normalized.startswith("FDG"):
        return "FDG_PET"
    return "MRI"
