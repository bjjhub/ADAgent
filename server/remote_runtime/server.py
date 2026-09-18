"""Loopback-only FastAPI service deployed on the GPU server."""

from __future__ import annotations

import hmac
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse

from remote_runtime.config import RemoteRuntimeConfig
from remote_runtime.coordinator import InferenceRunner, RemoteInferenceCoordinator
from remote_runtime.job_store import RemoteJobStore
from remote_runtime.runner import GpuInferenceRunner, resolve_upload_path
from remote_runtime.quantitative_runner import QuantitativeRuntimeError, resolve_quantitative_artifact
from remote_runtime.schemas import (
    ImagingBatchRequest,
    JobSubmission,
    QuantitativeAnalysisRequest,
    StructuredInferenceRequest,
)


def create_app(
    *,
    config: RemoteRuntimeConfig | None = None,
    runner: InferenceRunner | None = None,
) -> FastAPI:
    runtime_config = config or RemoteRuntimeConfig.from_env()
    runtime_config.validate()
    upload_root = Path(runtime_config.upload_root)
    upload_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    coordinator = RemoteInferenceCoordinator(
        store=RemoteJobStore(
            Path(runtime_config.job_root),
            retention_seconds=runtime_config.job_retention_seconds,
        ),
        runner=runner or GpuInferenceRunner(runtime_config=runtime_config),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await coordinator.shutdown()

    app = FastAPI(
        title="AD Remote Inference Runtime",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.config = runtime_config
    app.state.coordinator = coordinator

    async def authorize(authorization: str | None = Header(default=None)) -> None:
        expected = runtime_config.api_token
        if expected is None:
            return
        supplied = authorization.removeprefix("Bearer ") if authorization else ""
        if not hmac.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="REMOTE_AUTH_REQUIRED")

    @app.get("/health", dependencies=[Depends(authorize)])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status", dependencies=[Depends(authorize)])
    async def status() -> dict:
        return dict(await coordinator.runner.status())

    @app.post("/planner", response_model=JobSubmission, dependencies=[Depends(authorize)])
    async def planner(body: StructuredInferenceRequest) -> JobSubmission:
        return coordinator.submit(
            request_id=body.request_id,
            kind="PLANNER",
            payload=body.model_dump(mode="json", by_alias=True),
        )

    @app.post("/knowledge", response_model=JobSubmission, dependencies=[Depends(authorize)])
    async def knowledge(body: StructuredInferenceRequest) -> JobSubmission:
        return coordinator.submit(
            request_id=body.request_id,
            kind="KNOWLEDGE",
            payload=body.model_dump(mode="json", by_alias=True),
        )

    @app.post("/fusion", response_model=JobSubmission, dependencies=[Depends(authorize)])
    async def fusion(body: StructuredInferenceRequest) -> JobSubmission:
        return coordinator.submit(
            request_id=body.request_id,
            kind="FUSION",
            payload=body.model_dump(mode="json", by_alias=True),
        )

    @app.post("/imaging/batch", response_model=JobSubmission, dependencies=[Depends(authorize)])
    async def imaging_batch(body: ImagingBatchRequest) -> JobSubmission:
        return coordinator.submit(
            request_id=body.request_id,
            kind="IMAGING_BATCH",
            payload=body.model_dump(mode="json"),
            case_id=body.case_id,
        )

    @app.post("/quantitative", response_model=JobSubmission, dependencies=[Depends(authorize)])
    async def quantitative(body: QuantitativeAnalysisRequest) -> JobSubmission:
        return coordinator.submit(
            request_id=body.request_id,
            kind="QUANTITATIVE",
            payload=body.model_dump(mode="json"),
            case_id=body.case_id,
        )

    @app.get("/jobs/{job_id}", dependencies=[Depends(authorize)])
    async def get_job(job_id: str) -> dict:
        try:
            return coordinator.store.get(job_id).public()
        except (KeyError, ValueError):
            raise HTTPException(status_code=404, detail="REMOTE_JOB_NOT_FOUND") from None

    @app.get("/artifacts/{job_id}/{artifact_id}", dependencies=[Depends(authorize)])
    async def get_artifact(job_id: str, artifact_id: str) -> FileResponse:
        try:
            record = coordinator.store.get(job_id)
            if record.kind != "QUANTITATIVE" or record.status != "COMPLETED":
                raise KeyError("REMOTE_QUANTITATIVE_JOB_NOT_COMPLETED")
            path, metadata = resolve_quantitative_artifact(
                Path(runtime_config.artifact_root),
                job_id,
                artifact_id,
            )
        except (KeyError, ValueError, OSError, QuantitativeRuntimeError):
            raise HTTPException(status_code=404, detail="REMOTE_ARTIFACT_NOT_FOUND") from None
        return FileResponse(
            path,
            media_type=str(metadata.get("mime_type") or "application/octet-stream"),
            filename=str(metadata.get("filename") or path.name),
        )

    @app.post("/files/upload", dependencies=[Depends(authorize)])
    async def upload_file(
        request: Request,
        x_filename: str = Header(alias="X-Filename"),
    ) -> dict:
        file_id = f"file_{secrets.token_urlsafe(24)}"
        suffix, image_format = _image_suffix(x_filename)
        target = upload_root / f"{file_id}{suffix}"
        temporary = upload_root / f".{file_id}.{secrets.token_hex(4)}.upload"
        size = 0
        try:
            with temporary.open("xb") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > runtime_config.max_upload_bytes:
                        raise HTTPException(status_code=413, detail="REMOTE_UPLOAD_TOO_LARGE")
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "file_id": file_id,
            "format": image_format,
            "size_bytes": size,
        }

    return app


def _image_suffix(filename: str) -> tuple[str, str]:
    lowered = Path(filename).name.lower()
    if lowered.endswith(".nii.gz"):
        return ".nii.gz", "NIFTI_GZ"
    if lowered.endswith(".nii"):
        return ".nii", "NIFTI"
    if lowered.endswith(".png"):
        return ".png", "PNG"
    if lowered.endswith(".jpg"):
        return ".jpg", "JPEG"
    if lowered.endswith(".jpeg"):
        return ".jpeg", "JPEG"
    raise HTTPException(status_code=422, detail="REMOTE_IMAGE_FORMAT_UNSUPPORTED")
