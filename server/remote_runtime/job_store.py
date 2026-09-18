"""Crash-visible runtime job records; never an authoritative patient store."""

from __future__ import annotations

import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from remote_runtime.schemas import JobRecord


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class RemoteJobStore:
    def __init__(self, root: Path, *, retention_seconds: int) -> None:
        self.root = Path(root)
        self.retention_seconds = retention_seconds
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def create(
        self,
        *,
        request_id: str,
        kind: str,
        payload: Mapping[str, Any],
        case_id: str | None = None,
    ) -> JobRecord:
        existing = self.get_optional(request_id)
        if existing is not None:
            return existing
        now = utc_now()
        record = JobRecord(
            job_id=request_id,
            request_id=request_id,
            case_id=case_id,
            kind=kind,
            status="QUEUED",
            payload=dict(payload),
            created_at=now,
            updated_at=now,
        )
        self.save(record)
        return record

    def get(self, job_id: str) -> JobRecord:
        record = self.get_optional(job_id)
        if record is None:
            raise KeyError("REMOTE_JOB_NOT_FOUND")
        return record

    def get_optional(self, job_id: str) -> JobRecord | None:
        path = self._path(job_id)
        if not path.is_file():
            return None
        return JobRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def update(
        self,
        record: JobRecord,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        error: Mapping[str, Any] | None = None,
    ) -> JobRecord:
        updated = record.model_copy(
            update={"status": status, "result": result, "error": error, "updated_at": utc_now()}
        )
        self.save(updated)
        return updated

    def save(self, record: JobRecord) -> None:
        target = self._path(record.job_id)
        temporary = self.root / f".{record.job_id}.{secrets.token_hex(4)}.tmp"
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(record.model_dump(mode="json", by_alias=True), stream, ensure_ascii=False, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def mark_interrupted_jobs(self) -> None:
        for path in self.root.glob("REQ_*.json"):
            try:
                record = JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if record.status in {"QUEUED", "RUNNING"}:
                self.update(
                    record,
                    status="FAILED",
                    error={"code": "REMOTE_RUNTIME_RESTARTED"},
                )

    def cleanup_expired(self) -> int:
        cutoff = time.time() - self.retention_seconds
        removed = 0
        for path in self.root.glob("REQ_*.json"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    def _path(self, job_id: str) -> Path:
        if not job_id.startswith("REQ_") or not job_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("REMOTE_JOB_ID_INVALID")
        path = self.root / f"{job_id}.json"
        if path.parent.resolve() != self.root.resolve():
            raise ValueError("REMOTE_JOB_PATH_UNSAFE")
        return path
