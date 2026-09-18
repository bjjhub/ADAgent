"""Server-only paths and retention policy for remote inference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


RUNTIME_ROOT = "/mnt/sharedisk/linzihao/runtime"


@dataclass(frozen=True)
class RemoteRuntimeConfig:
    host: str = "127.0.0.1"
    port: int = 8100
    runtime_root: str = RUNTIME_ROOT
    upload_root: str = f"{RUNTIME_ROOT}/uploads"
    job_root: str = f"{RUNTIME_ROOT}/jobs"
    artifact_root: str = f"{RUNTIME_ROOT}/artifacts"
    log_root: str = f"{RUNTIME_ROOT}/logs"
    max_upload_bytes: int = 4 * 1024 * 1024 * 1024
    job_retention_seconds: int = 7 * 24 * 60 * 60
    api_token: str | None = None
    quantitative_package_root: str = "/mnt/sharedisk/linzihao/adni_remote_imaging/tool_runtime"
    quantitative_roi95_mapping_path: str = "/mnt/sharedisk/linzihao/adni_remote_imaging/manifests/roi95_mapping.csv"
    quantitative_freesurfer_license_path: str = "/mnt/sharedisk/linzihao/adni_remote_imaging/licenses/license.txt"
    quantitative_profiles_path: str = ""
    quantitative_fastsurfer_image: str = "fastsurfer-offline:cu118-v2.5.4"
    quantitative_ants_image: str = "antsx/ants:ad-workbench-pinned"
    quantitative_fastsurfer_device: str = "cuda:0"
    quantitative_fastsurfer_threads: int = 4
    quantitative_fastsurfer_container_user: str = "0:0"
    quantitative_timeout_seconds: int = 18000

    @classmethod
    def from_env(cls) -> "RemoteRuntimeConfig":
        root = os.environ.get("REMOTE_RUNTIME_ROOT", RUNTIME_ROOT).rstrip("/")
        profiles_value = os.environ.get("REMOTE_QUANTITATIVE_PROFILES_PATH", "bundled").strip()
        profiles_path = (
            str(Path(__file__).with_name("quantitative_profiles.json"))
            if profiles_value.lower() == "bundled" or not profiles_value
            else profiles_value
        )
        config = cls(
            host=os.environ.get("REMOTE_RUNTIME_HOST", "127.0.0.1"),
            port=int(os.environ.get("REMOTE_RUNTIME_PORT", "8100")),
            runtime_root=root,
            upload_root=os.environ.get("REMOTE_RUNTIME_UPLOAD_ROOT", f"{root}/uploads"),
            job_root=os.environ.get("REMOTE_RUNTIME_JOB_ROOT", f"{root}/jobs"),
            artifact_root=os.environ.get("REMOTE_RUNTIME_ARTIFACT_ROOT", f"{root}/artifacts"),
            log_root=os.environ.get("REMOTE_RUNTIME_LOG_ROOT", f"{root}/logs"),
            max_upload_bytes=int(os.environ.get("REMOTE_RUNTIME_MAX_UPLOAD_BYTES", str(cls.max_upload_bytes))),
            job_retention_seconds=int(
                os.environ.get("REMOTE_RUNTIME_JOB_RETENTION_SECONDS", str(cls.job_retention_seconds))
            ),
            api_token=os.environ.get("REMOTE_INFERENCE_API_TOKEN") or None,
            quantitative_package_root=os.environ.get("REMOTE_QUANTITATIVE_PACKAGE_ROOT", cls.quantitative_package_root),
            quantitative_roi95_mapping_path=os.environ.get("REMOTE_QUANTITATIVE_ROI95_MAPPING_PATH", cls.quantitative_roi95_mapping_path),
            quantitative_freesurfer_license_path=os.environ.get("REMOTE_QUANTITATIVE_FREESURFER_LICENSE_PATH", cls.quantitative_freesurfer_license_path),
            quantitative_profiles_path=profiles_path,
            quantitative_fastsurfer_image=os.environ.get("REMOTE_QUANTITATIVE_FASTSURFER_IMAGE", cls.quantitative_fastsurfer_image),
            quantitative_ants_image=os.environ.get("REMOTE_QUANTITATIVE_ANTS_IMAGE", cls.quantitative_ants_image),
            quantitative_fastsurfer_device=os.environ.get("REMOTE_QUANTITATIVE_FASTSURFER_DEVICE", cls.quantitative_fastsurfer_device),
            quantitative_fastsurfer_threads=int(os.environ.get("REMOTE_QUANTITATIVE_FASTSURFER_THREADS", str(cls.quantitative_fastsurfer_threads))),
            quantitative_fastsurfer_container_user=os.environ.get("REMOTE_QUANTITATIVE_FASTSURFER_CONTAINER_USER", cls.quantitative_fastsurfer_container_user),
            quantitative_timeout_seconds=int(os.environ.get("REMOTE_QUANTITATIVE_TIMEOUT_SECONDS", str(cls.quantitative_timeout_seconds))),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("REMOTE_RUNTIME_MUST_BIND_LOOPBACK")
        if not 1 <= self.port <= 65535:
            raise ValueError("REMOTE_RUNTIME_PORT_INVALID")
        root = Path(self.runtime_root)
        if root != Path("/mnt/sharedisk/linzihao/runtime") and not _is_test_path(root):
            raise ValueError("REMOTE_RUNTIME_ROOT_MUST_USE_SHARED_DISK")
        for child in (self.upload_root, self.job_root, self.artifact_root, self.log_root):
            path = Path(child)
            if not _is_within(path, root):
                raise ValueError("REMOTE_RUNTIME_CHILD_PATH_OUTSIDE_ROOT")
        if self.max_upload_bytes <= 0 or self.job_retention_seconds <= 0 or self.quantitative_timeout_seconds <= 0 or self.quantitative_fastsurfer_threads <= 0:
            raise ValueError("REMOTE_RUNTIME_LIMIT_INVALID")
        if self.quantitative_fastsurfer_device != "cuda:0":
            raise ValueError("REMOTE_QUANTITATIVE_GPU0_REQUIRED")
        if not self.quantitative_fastsurfer_image or not self.quantitative_ants_image:
            raise ValueError("REMOTE_QUANTITATIVE_IMAGE_REQUIRED")
        if not _is_test_path(root):
            required = (
                Path(self.quantitative_package_root) / "ad_multimodal_imaging" / "api" / "engine.py",
                Path(self.quantitative_roi95_mapping_path),
                Path(self.quantitative_freesurfer_license_path),
                Path(self.quantitative_profiles_path),
            )
            if any(not path.is_file() for path in required):
                raise ValueError("REMOTE_QUANTITATIVE_DEPENDENCY_MISSING")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _is_test_path(path: Path) -> bool:
    return os.environ.get("REMOTE_RUNTIME_ALLOW_TEST_ROOT") == "1" and bool(str(path))
