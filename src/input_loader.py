from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Iterable

from src.config_loader import resolve_path
from src.domain import CaseSpec, MODALITY_FIELDS
from src.errors import InputError


LABEL_FIELDS = {
    "final_label", "ground_truth", "true_label", "diagnosis", "dx", "research_group",
    "research_group_at_t1", "source_group", "source_group_label", "risk_target",
}


def read_records(path: Path, *, sheet_name: str | int | None = 0) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if not path.is_file():
        raise InputError("CLINICAL_FILE_MISSING", f"临床文件不存在: {path}", location=str(path))
    # Some exported clinical workbooks retain a .csv filename. Detect the
    # OOXML ZIP signature before dispatching by extension.
    is_ooxml_workbook = zipfile.is_zipfile(path)
    if suffix == ".csv" and not is_ooxml_workbook:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return [dict(row) for row in csv.DictReader(stream)]
    if suffix in {".xlsx", ".xls"} or is_ooxml_workbook:
        try:
            import pandas as pd
        except ImportError as exc:
            raise InputError("EXCEL_DEPENDENCY_MISSING", "读取 Excel 需要 pandas 和 openpyxl") from exc
        try:
            engine = "openpyxl" if is_ooxml_workbook else None
            frame = pd.read_excel(path, sheet_name=sheet_name, engine=engine)
        except Exception as exc:
            raise InputError("CLINICAL_EXCEL_READ_FAILED", f"无法读取 Excel 临床文件: {exc}", location=str(path)) from exc
        return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and isinstance(value.get("records"), list):
            value = value["records"]
        if isinstance(value, dict):
            value = [value]
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise InputError("CLINICAL_JSON_INVALID", "JSON 临床文件必须是对象、对象数组或 {records:[...]}", location=str(path))
        return [dict(item) for item in value]
    if suffix == ".txt":
        return [{"clinical_text": path.read_text(encoding="utf-8") }]
    raise InputError("CLINICAL_FORMAT_UNSUPPORTED", f"不支持的临床格式: {suffix}", location=str(path))


def select_clinical_record(case: CaseSpec, config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    path = case.clinical_record_path
    if path is None:
        return {}, {"status": "MISSING", "reason": "CLINICAL_RECORD_NOT_PROVIDED"}
    selector = dict(config.get("clinical", {}).get("selector", {}))
    selector.update(case.clinical_selector)
    records = read_records(path, sheet_name=selector.get("sheet_name", 0))
    case_column = selector.get("case_id_column")
    visit_column = selector.get("visit_id_column")
    if len(records) > 1 and not case_column:
        raise InputError("CLINICAL_SELECTOR_REQUIRED", f"临床表包含 {len(records)} 行，必须配置病例编号列", location=str(path))
    selected = records
    if case_column:
        wanted = str(selector.get("case_id_value") or case.case_id)
        selected = [row for row in selected if str(row.get(case_column, "")).strip() == wanted]
    if visit_column:
        wanted_visit = selector.get("visit_id_value") or case.visit_id
        if wanted_visit is None:
            raise InputError("VISIT_SELECTOR_REQUIRED", "已配置访视列，但当前病例没有 visit_id", location=str(path))
        selected = [row for row in selected if str(row.get(visit_column, "")).strip() == str(wanted_visit)]
    if len(selected) != 1:
        code = "CLINICAL_RECORD_NOT_FOUND" if not selected else "CLINICAL_RECORD_AMBIGUOUS"
        raise InputError(code, f"临床记录匹配数量为 {len(selected)}，要求恰好 1 行", location=str(path))
    clinical_config = config.get("clinical", {})
    allowed = list(clinical_config.get("allowed_input_fields") or [])
    if not allowed:
        raise InputError("CLINICAL_ALLOWLIST_EMPTY", "clinical.allowed_input_fields 不能为空")
    field_mapping = dict(clinical_config.get("field_mapping") or {})
    normalized = {
        str(field_mapping.get(source_name) or source_name): value
        for source_name, value in selected[0].items()
    }
    forbidden = {
        key for key in selected[0]
        if key.lower() in LABEL_FIELDS or str(field_mapping.get(key) or key).lower() in LABEL_FIELDS
    }
    safe = {
        key: normalized[key]
        for key in allowed
        if key in normalized and key.lower() not in LABEL_FIELDS and normalized[key] not in (None, "")
    }
    return safe, {
        "status": "AVAILABLE" if safe else "EMPTY_AFTER_ALLOWLIST",
        "source": str(path),
        "selected_row_count": 1,
        "allowed_fields_used": sorted(safe),
        "configured_field_mapping": field_mapping,
        "excluded_label_fields_present": sorted(forbidden),
    }


def resolve_imaging_path(raw_path: Path | None, modality: str, config: dict[str, Any]) -> tuple[Path | None, dict[str, Any]]:
    if raw_path is None:
        return None, {"status": "MISSING", "reason": f"{modality}_NOT_PROVIDED"}
    if not raw_path.exists():
        return None, {"status": "MISSING", "reason": "PATH_NOT_FOUND", "configured_path": str(raw_path)}
    accepted = tuple(str(item).lower() for item in config.get("imaging", {}).get("accepted_suffixes", [".nii", ".nii.gz"]))
    if raw_path.is_file():
        if not raw_path.name.lower().endswith(accepted):
            raise InputError("IMAGE_FORMAT_UNSUPPORTED", f"{modality} 文件格式不受支持: {raw_path}", location=str(raw_path))
        return raw_path.resolve(), {"status": "AVAILABLE", "selection_rule": "EXPLICIT_FILE", "path": str(raw_path.resolve())}
    rules = config.get("imaging", {}).get("directory_selection", {}).get(modality, {})
    patterns = list(rules.get("patterns") or [])
    if not patterns:
        raise InputError("IMAGE_DIRECTORY_RULE_MISSING", f"{modality} 是目录但未配置候选规则", location=str(raw_path))
    recursive = bool(rules.get("recursive", False))
    candidates: list[Path] = []
    for pattern in patterns:
        iterator: Iterable[Path] = raw_path.rglob(pattern) if recursive else raw_path.glob(pattern)
        candidates.extend(item.resolve() for item in iterator if item.is_file())
    unique = sorted(set(candidates), key=lambda item: str(item).lower())
    if len(unique) != 1:
        code = "IMAGE_NOT_FOUND" if not unique else "IMAGE_PATH_AMBIGUOUS"
        raise InputError(code, f"{modality} 目录匹配到 {len(unique)} 个候选，要求恰好 1 个", location=str(raw_path))
    return unique[0], {"status": "AVAILABLE", "selection_rule": "EXPLICIT_DIRECTORY_GLOB", "path": str(unique[0]), "patterns": patterns}


def case_from_mapping(project_root: Path, row: dict[str, Any], *, source_row: int | None = None) -> CaseSpec:
    case_id = str(row.get("case_id") or "").strip()
    if not case_id:
        raise InputError("CASE_ID_REQUIRED", "病例缺少 case_id")
    values: dict[str, Any] = {"case_id": case_id, "visit_id": str(row.get("visit_id") or "").strip() or None, "source_row": source_row}
    for field_name in MODALITY_FIELDS.values():
        values[field_name] = resolve_path(project_root, row.get(field_name))
    values["clinical_selector"] = dict(row.get("clinical_selector") or {})
    return CaseSpec(**values)


def load_single_case(project_root: Path, config: dict[str, Any]) -> CaseSpec:
    return case_from_mapping(project_root, dict(config.get("single_case") or {}))


def load_batch_cases(project_root: Path, config: dict[str, Any]) -> tuple[list[CaseSpec], list[dict[str, Any]]]:
    batch = config.get("batch", {})
    source_type = batch.get("input_type", "manifest")
    issues: list[dict[str, Any]] = []
    if source_type == "manifest":
        path = resolve_path(project_root, batch.get("manifest_path"), allow_empty=False)
        rows = read_records(path, sheet_name=batch.get("sheet_name", 0))
    elif source_type == "table_and_image_root":
        path = resolve_path(project_root, batch.get("clinical_table_path"), allow_empty=False)
        rows = _rows_from_table_and_root(project_root, config, read_records(path, sheet_name=batch.get("sheet_name", 0)), path)
    else:
        raise InputError("BATCH_INPUT_TYPE_INVALID", f"未知批量输入方式: {source_type}")
    cases: list[CaseSpec] = []
    identities: set[tuple[str, str | None]] = set()
    for index, row in enumerate(rows, start=2):
        try:
            case = case_from_mapping(project_root, row, source_row=index)
            if case.clinical_record_path and not case.clinical_selector:
                case.clinical_selector = {
                    "case_id_column": batch.get("clinical_case_id_column", "case_id"),
                    "case_id_value": case.case_id,
                }
                visit_column = batch.get("clinical_visit_id_column", "visit_id")
                if visit_column and case.visit_id:
                    case.clinical_selector.update({"visit_id_column": visit_column, "visit_id_value": case.visit_id})
            identity = (case.case_id, case.visit_id)
            if identity in identities:
                raise InputError("DUPLICATE_CASE_VISIT", f"重复病例/访视: {identity}")
            identities.add(identity)
            cases.append(case)
        except InputError as exc:
            issues.append({"row": index, "code": exc.code, "message": str(exc)})
    return cases, issues


def _rows_from_table_and_root(project_root: Path, config: dict[str, Any], records: list[dict[str, Any]], clinical_path: Path) -> list[dict[str, Any]]:
    batch = config.get("batch", {})
    case_col = batch.get("case_id_column")
    visit_col = batch.get("visit_id_column")
    image_root = resolve_path(project_root, batch.get("image_root"), allow_empty=False)
    templates = batch.get("image_path_templates") or {}
    if not case_col:
        raise InputError("BATCH_CASE_COLUMN_REQUIRED", "table_and_image_root 必须配置 case_id_column")
    rows: list[dict[str, Any]] = []
    for source in records:
        case_id = str(source.get(case_col) or "").strip()
        visit_id = str(source.get(visit_col) or "").strip() if visit_col else ""
        row: dict[str, Any] = {
            "case_id": case_id,
            "visit_id": visit_id,
            "clinical_record_path": str(clinical_path),
            "clinical_selector": {"case_id_column": case_col, "case_id_value": case_id},
        }
        if visit_col:
            row["clinical_selector"].update({"visit_id_column": visit_col, "visit_id_value": visit_id})
        for field_name in ("mri_path", "abeta_pet_path", "fdg_pet_path"):
            template = templates.get(field_name)
            row[field_name] = str(image_root / template.format(case_id=case_id, visit_id=visit_id)) if template else ""
        rows.append(row)
    return rows
