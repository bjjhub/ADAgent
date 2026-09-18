from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.io_utils import write_json


@dataclass
class CaseState:
    case: str
    visit: str | None
    clinical: dict[str, Any]
    files: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    assessment: str = ""
    open_questions: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    history_summary: str = ""
    counters: dict[str, int] = field(default_factory=lambda: {
        "rounds": 0,
        "tool_calls": 0,
        "reflection_calls": 0,
        "model_calls": 0,
    })

    def add_file(
        self,
        path: Path | str,
        *,
        modality: str,
        source_kind: str,
        purpose: str,
        space: str | None = None,
        parent_ids: list[str] | None = None,
    ) -> str:
        resolved = str(Path(path).resolve())
        for item in self.files:
            if item["path"] == resolved and item["purpose"] == purpose:
                return str(item["file_id"])
        file_id = f"image_{len(self.files) + 1:03d}"
        self.files.append({
            "file_id": file_id,
            "path": resolved,
            "modality": modality,
            "source_kind": source_kind,
            "purpose": purpose,
            "space": space,
            "parent_ids": list(parent_ids or []),
            "format": _file_format(Path(path)),
        })
        return file_id

    def add_result(
        self,
        *,
        tool: str,
        question: str,
        inputs: list[str],
        content: dict[str, Any],
        status: str,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        result = {
            "result_id": f"result_{len(self.results) + 1:03d}",
            "tool": tool,
            "question": question,
            "inputs": list(inputs),
            "status": status,
            "content": content,
            "limitations": list(limitations or []),
        }
        self.results.append(result)
        return result

    def add_history(self, item: dict[str, Any], history_path: Path | None = None) -> None:
        self.history.append(item)
        if history_path is not None:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    def file(self, file_id: str) -> dict[str, Any]:
        for item in self.files:
            if item["file_id"] == file_id:
                return item
        raise KeyError(file_id)

    def result(self, result_id: str) -> dict[str, Any]:
        for item in self.results:
            if item["result_id"] == result_id:
                return item
        raise KeyError(result_id)

    def has_ref(self, ref_id: str) -> bool:
        return any(item["file_id"] == ref_id for item in self.files) or any(
            item["result_id"] == ref_id for item in self.results
        )

    def public_files(self) -> list[dict[str, Any]]:
        return [{key: value for key, value in item.items() if key != "path"} for item in self.files]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, case_dir: Path) -> None:
        write_json(case_dir / "state.json", self.to_dict())
        write_json(case_dir / "files.json", {"files": self.files})


def _file_format(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return "NIFTI_GZ"
    if name.endswith(".nii"):
        return "NIFTI"
    if name.endswith(".png"):
        return "PNG"
    if name.endswith((".jpg", ".jpeg")):
        return "JPEG"
    return path.suffix.lstrip(".").upper() or "UNKNOWN"
