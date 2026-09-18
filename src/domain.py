from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


MODALITY_FIELDS = {
    "CLINICAL_RECORD": "clinical_record_path",
    "MRI": "mri_path",
    "ABETA_PET": "abeta_pet_path",
    "FDG_PET": "fdg_pet_path",
}


@dataclass
class CaseSpec:
    case_id: str
    visit_id: str | None = None
    clinical_record_path: Path | None = None
    mri_path: Path | None = None
    abeta_pet_path: Path | None = None
    fdg_pet_path: Path | None = None
    clinical_selector: dict[str, Any] = field(default_factory=dict)
    source_row: int | None = None
    preflight_issues: list[dict[str, str]] = field(default_factory=list)

    def modality_paths(self) -> dict[str, Path | None]:
        return {name: getattr(self, field_name) for name, field_name in MODALITY_FIELDS.items()}

    def public(self) -> dict[str, Any]:
        value = asdict(self)
        for key in MODALITY_FIELDS.values():
            value[key] = str(value[key]) if value[key] else None
        return value


@dataclass
class ToolCallResult:
    status: str
    tool_id: str
    modality: str
    output: dict[str, Any]
    error_code: str | None = None
    error_message: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
