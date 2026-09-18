"""Persistent asynchronous job coordination for remote inference calls."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any, Protocol

from remote_runtime.job_store import RemoteJobStore
from remote_runtime.schemas import JobRecord, JobSubmission


LOGGER = logging.getLogger(__name__)


class RemoteJobFailure(RuntimeError):
    def __init__(self, code: str, *, result: Mapping[str, Any]) -> None:
        super().__init__(code)
        self.code = code
        self.result = dict(result)


class InferenceRunner(Protocol):
    async def run(self, *, kind: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...

    async def status(self) -> Mapping[str, Any]: ...

    async def shutdown(self) -> None: ...


class RemoteInferenceCoordinator:
    def __init__(self, *, store: RemoteJobStore, runner: InferenceRunner) -> None:
        self.store = store
        self.runner = runner
        self._tasks: set[asyncio.Task[None]] = set()
        self.store.mark_interrupted_jobs()
        self.store.cleanup_expired()

    def submit(
        self,
        *,
        request_id: str,
        kind: str,
        payload: Mapping[str, Any],
        case_id: str | None = None,
    ) -> JobSubmission:
        existing = self.store.get_optional(request_id)
        if existing is not None:
            return _submission(existing)
        record = self.store.create(
            request_id=request_id,
            kind=kind,
            payload=payload,
            case_id=case_id,
        )
        task = asyncio.create_task(self._execute(record))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return _submission(record)

    async def _execute(self, record: JobRecord) -> None:
        running = self.store.update(record, status="RUNNING")
        try:
            result = await self.runner.run(kind=running.kind, payload=running.payload)
        except asyncio.CancelledError:
            self.store.update(running, status="FAILED", error={"code": "REMOTE_JOB_CANCELLED"})
            raise
        except RemoteJobFailure as exc:
            self.store.update(
                running,
                status="FAILED",
                result=exc.result,
                error=_safe_error_record(exc),
            )
        except Exception as exc:
            LOGGER.exception("remote_job_failed job_id=%s kind=%s", running.job_id, running.kind)
            self.store.update(
                running,
                status="FAILED",
                error=_safe_error_record(exc),
            )
        else:
            self.store.update(running, status="COMPLETED", result=result)

    async def shutdown(self) -> None:
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        await self.runner.shutdown()


def _submission(record: JobRecord) -> JobSubmission:
    return JobSubmission(
        job_id=record.job_id,
        request_id=record.request_id,
        kind=record.kind,
        status=record.status,
    )


def _safe_error_code(exc: Exception) -> str:
    explicit = str(getattr(exc, "code", ""))
    if explicit:
        return explicit[:128]
    text = str(exc)
    allowed = (
        "BAICHUAN_",
        "MEDGEMMA_",
        "HULU_",
        "GPU_",
        "REMOTE_",
        "MODEL_",
        "NVIDIA_",
    )
    if text and any(text.startswith(prefix) for prefix in allowed):
        return text.split(":", 1)[0][:128]
    return f"REMOTE_{type(exc).__name__.upper()}"


def _safe_error_record(exc: Exception) -> dict[str, Any]:
    record: dict[str, Any] = {"code": _safe_error_code(exc)}
    diagnostics = getattr(exc, "diagnostics", None)
    if isinstance(diagnostics, Mapping):
        # The remote job store is the controlled diagnostic boundary. Ordinary
        # logs above contain only exception type/code and never this payload.
        record["diagnostics"] = dict(diagnostics)
    return record
