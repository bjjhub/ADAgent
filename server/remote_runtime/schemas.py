"""Strict wire contracts shared by the remote runtime endpoints."""

from __future__ import annotations

from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


STRICT = ConfigDict(extra="forbid")
REQUEST_PATTERN = r"^REQ_[A-Za-z0-9_-]{16,96}$"


class StructuredInferenceRequest(BaseModel):
    model_config = STRICT

    request_id: str = Field(pattern=REQUEST_PATTERN)
    purpose: str = Field(min_length=1, max_length=64)
    messages: tuple[Mapping[str, Any], ...] = Field(min_length=1, max_length=16)
    schema_: Mapping[str, Any] = Field(alias="schema")
    temperature: float = Field(ge=0.0, le=1.0)
    output_policy: Literal["STAGE_AWARE", "MAX_REMAINING"] = "STAGE_AWARE"
    stage_max_output_tokens: int | None = Field(default=None, ge=1)


class RemoteImagingInput(BaseModel):
    model_config = STRICT

    artifact_ref: str = Field(min_length=1, max_length=1280)
    role: str = Field(min_length=1, max_length=400)
    source_kind: Literal["RAW", "DERIVED"]
    modality: Literal["MRI", "ABETA_PET", "FDG_PET"]
    file_id: str = Field(pattern=r"^file_[A-Za-z0-9_-]{24,96}$")
    parent_artifact_ref: str | None = Field(default=None, max_length=1280)
    version_id: str | None = Field(default=None, max_length=800)
    space: str | None = Field(default=None, max_length=400)
    region: str | None = Field(default=None, max_length=800)
    qc_status: str | None = Field(default=None, max_length=400)
    display: Mapping[str, Any] = Field(default_factory=dict)


class RemoteImagingTask(BaseModel):
    model_config = STRICT

    task_id: str = Field(min_length=1, max_length=640)
    artifact_ref: str = Field(min_length=1, max_length=1280)
    modality: Literal["MRI", "ABETA_PET", "FDG_PET"]
    file_id: str | None = Field(default=None, pattern=r"^file_[A-Za-z0-9_-]{24,96}$")
    inputs: tuple[RemoteImagingInput, ...] = Field(default=(), max_length=4)
    prompt: str = Field(min_length=1, max_length=12000)
    output_schema: Mapping[str, Any]
    max_output_tokens: int = Field(default=4096, ge=1, le=8192)

    @model_validator(mode="after")
    def has_image_inputs(self) -> "RemoteImagingTask":
        if self.file_id is None and not self.inputs:
            raise ValueError("REMOTE_IMAGING_INPUT_REQUIRED")
        return self


class ImagingBatchRequest(BaseModel):
    model_config = STRICT

    request_id: str = Field(pattern=REQUEST_PATTERN)
    case_id: str = Field(min_length=1, max_length=640)
    tasks: tuple[RemoteImagingTask, ...] = Field(min_length=1, max_length=40)


class RemoteQuantitativeInput(BaseModel):
    model_config = STRICT

    modality: Literal["MRI", "ABETA_PET", "FDG_PET"]
    file_id: str = Field(pattern=r"^file_[A-Za-z0-9_-]{24,96}$")


class QuantitativeAnalysisRequest(BaseModel):
    model_config = STRICT

    request_id: str = Field(pattern=REQUEST_PATTERN)
    case_id: str = Field(min_length=1, max_length=640)
    visit_id: str | None = Field(default=None, max_length=128)
    inputs: tuple[RemoteQuantitativeInput, ...] = Field(min_length=1, max_length=3)
    operation: Literal[
        "FULL_CASE", "MRI_ANALYZE", "ABETA_PET_QUANTIFY", "FDG_PET_QUANTIFY", "IMAGE_REGISTER"
    ] = "FULL_CASE"
    reference_profile: str | None = Field(default=None, min_length=1, max_length=160)
    requested_regions: tuple[str, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def unique_modalities_with_mri(self) -> "QuantitativeAnalysisRequest":
        modalities = [item.modality for item in self.inputs]
        if len(modalities) != len(set(modalities)):
            raise ValueError("REMOTE_QUANTITATIVE_MODALITY_DUPLICATED")
        if "MRI" not in modalities:
            raise ValueError("REMOTE_QUANTITATIVE_MRI_REQUIRED")
        selected = set(modalities)
        expected = {
            "MRI_ANALYZE": {"MRI"},
            "ABETA_PET_QUANTIFY": {"MRI", "ABETA_PET"},
            "FDG_PET_QUANTIFY": {"MRI", "FDG_PET"},
        }.get(self.operation)
        if expected is not None and selected != expected:
            raise ValueError("REMOTE_QUANTITATIVE_OPERATION_INPUT_MISMATCH")
        if self.operation == "IMAGE_REGISTER" and (
            len(selected) != 2 or not selected.intersection({"ABETA_PET", "FDG_PET"})
        ):
            raise ValueError("REMOTE_QUANTITATIVE_REGISTRATION_INPUT_MISMATCH")
        if self.reference_profile and self.operation not in {"ABETA_PET_QUANTIFY", "FDG_PET_QUANTIFY", "FULL_CASE"}:
            raise ValueError("REMOTE_REFERENCE_PROFILE_OPERATION_INVALID")
        return self


class JobSubmission(BaseModel):
    model_config = STRICT

    job_id: str
    request_id: str
    kind: Literal["PLANNER", "KNOWLEDGE", "FUSION", "IMAGING_BATCH", "QUANTITATIVE"]
    status: Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED"]


class JobRecord(BaseModel):
    model_config = STRICT

    schema_version: Literal["remote_job.v1"] = "remote_job.v1"
    job_id: str
    request_id: str
    case_id: str | None = None
    kind: Literal["PLANNER", "KNOWLEDGE", "FUSION", "IMAGING_BATCH", "QUANTITATIVE"]
    status: Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED"]
    payload: Mapping[str, Any]
    result: Mapping[str, Any] | None = None
    error: Mapping[str, Any] | None = None
    created_at: str
    updated_at: str

    def public(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "request_id": self.request_id,
            "case_id": self.case_id,
            "kind": self.kind,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
