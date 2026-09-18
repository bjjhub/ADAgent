"""Central configuration for isolated single-GPU model scheduling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal


MODEL_ROOT = "/mnt/sharedisk/linzihao/models"


@dataclass(frozen=True)
class ModelDeploymentConfig:
    """Deployment details for one physical model, addressed by a logical role."""

    role: str
    model_path: str
    served_model_name: str
    backend: Literal["vllm_openai", "local_transformers"]
    host: str
    port: int | None
    gpu_id: int
    dtype: str
    quantization: str | None
    max_model_len: int
    max_output_tokens: int
    timeout_seconds: int
    healthcheck_url: str | None
    executable: str

    @property
    def base_url(self) -> str | None:
        if self.backend != "vllm_openai" or self.port is None:
            return None
        return f"http://{self.host}:{self.port}/v1"


@dataclass(frozen=True)
class ModelSchedulingConfig:
    enabled: bool = False
    single_gpu_mode: bool = True
    gpu_id: int = 0
    model_root: str = MODEL_ROOT
    baichuan_model_path: str = f"{MODEL_ROOT}/Baichuan-M2-32B-GPTQ-Int4"
    baichuan_vllm_bin: str = "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/vllm"
    baichuan_python: str = "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/python"
    baichuan_host: str = "127.0.0.1"
    baichuan_port: int = 8001
    baichuan_served_model_name: str = "baichuan-m2-32b"
    baichuan_target_total_window_tokens: int = 131072
    baichuan_max_model_len: int = 65536
    baichuan_validation_status: str = "VLLM_0_11_2_GPTQ_MARLIN_65536_STRUCTURED_EOS_VERIFIED_TARGET_131072_UNSUPPORTED_SINGLE_GPU"
    baichuan_max_output_tokens: int = 131072
    baichuan_gpu_memory_utilization: float = 0.90
    baichuan_dtype: str = "auto"
    baichuan_quantization: str | None = "gptq_marlin"
    baichuan_timeout_seconds: int = 600
    hulu_model_path: str = f"{MODEL_ROOT}/Hulu-Med-14B"
    hulu_served_model_name: str = "hulu-med-14b"
    hulu_python: str = "/home/linzihao/.conda/envs/hulumed/bin/python"
    hulu_nii_num_slices: int = 64
    hulu_nii_axis: int = 2
    hulu_attention_impl: str = "sdpa"
    hulu_target_position_window_tokens: int = 40960
    hulu_position_window_tokens: int = 40960
    hulu_validation_status: str = "PROCESSOR_AND_SHORT_GENERATION_VERIFIED_FULL_WINDOW_NOT_STRESS_TESTED"
    hulu_max_output_tokens: int = 40960
    hulu_preprocessor_max_input_tokens: int = 40960
    hulu_legacy_preprocessor_limit_tokens: int = 16384
    hulu_task_timeout_seconds: int = 600
    hulu_oom_retry_count: int = 1
    hulu_oom_fallback_slices: int = 32
    hulu_dtype: str = "bfloat16"
    hulu_quantization: str | None = None
    medgemma_model_path: str = f"{MODEL_ROOT}/MedGemma-27B-GPTQ-INT4"
    medgemma_vllm_bin: str = "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/vllm"
    medgemma_host: str = "127.0.0.1"
    medgemma_port: int = 8002
    medgemma_served_model_name: str = "medgemma-27b"
    medgemma_target_total_window_tokens: int = 131072
    medgemma_max_model_len: int = 131072
    medgemma_validation_status: str = "SERVICE_START_AND_SHORT_EOS_VERIFIED_FULL_WINDOW_NOT_STRESS_TESTED"
    medgemma_max_output_tokens: int = 8192
    medgemma_gpu_memory_utilization: float = 0.85
    medgemma_dtype: str = "auto"
    medgemma_quantization: str | None = "compressed-tensors"
    medgemma_timeout_seconds: int = 600
    structured_safety_margin_tokens: int = 512
    structured_minimum_output_tokens: int = 1
    structured_max_unbounded_string_characters: int = 4096
    structured_max_unbounded_array_items: int = 64
    baichuan_engine_mode: str = "v1"
    baichuan_structured_output_backend: str = "auto"
    baichuan_trust_remote_code: bool = True
    baichuan_generation_config: str = "vllm"
    baichuan_disable_log_requests: bool = True
    medgemma_structured_output_backend: str = "auto"
    model_start_timeout_seconds: int = 600
    model_stop_timeout_seconds: int = 90
    gpu_free_timeout_seconds: int = 600
    gpu_free_threshold_mb: int = 1024
    state_root: str = "data/runtime/agent_state"
    scheduler_lock_path: str = "data/runtime/model_scheduler/gpu.lock"
    model_log_root: str = "data/runtime/model_scheduler/logs"

    def __post_init__(self) -> None:
        if self.gpu_id < 0:
            raise ValueError("gpu_id must be non-negative")
        if not 0.0 < self.baichuan_gpu_memory_utilization <= 1.0:
            raise ValueError("baichuan_gpu_memory_utilization must be in (0, 1]")
        if not 0.0 < self.medgemma_gpu_memory_utilization <= 1.0:
            raise ValueError("medgemma_gpu_memory_utilization must be in (0, 1]")
        if self.hulu_nii_num_slices <= 0 or self.hulu_oom_fallback_slices <= 0:
            raise ValueError("Hulu slice counts must be positive")
        if min(
            self.hulu_target_position_window_tokens,
            self.hulu_position_window_tokens,
            self.hulu_max_output_tokens,
            self.hulu_preprocessor_max_input_tokens,
            self.hulu_legacy_preprocessor_limit_tokens,
        ) <= 0:
            raise ValueError("Hulu token limits must be positive")
        if self.hulu_position_window_tokens > self.hulu_target_position_window_tokens:
            raise ValueError("Hulu effective position window must not exceed its target")
        if self.hulu_preprocessor_max_input_tokens > self.hulu_target_position_window_tokens:
            raise ValueError("Hulu preprocessor limit must not exceed its target position window")
        if min(self.baichuan_target_total_window_tokens, self.baichuan_max_model_len, self.baichuan_max_output_tokens) <= 0:
            raise ValueError("Baichuan token limits must be positive")
        if self.baichuan_max_model_len > self.baichuan_target_total_window_tokens:
            raise ValueError("Baichuan effective window must not exceed its target")
        if min(self.medgemma_target_total_window_tokens, self.medgemma_max_model_len, self.medgemma_max_output_tokens) <= 0:
            raise ValueError("MedGemma token limits must be positive")
        if self.medgemma_max_model_len > self.medgemma_target_total_window_tokens:
            raise ValueError("MedGemma effective window must not exceed its target")
        if self.structured_safety_margin_tokens < 0 or min(
            self.structured_minimum_output_tokens,
            self.structured_max_unbounded_string_characters,
            self.structured_max_unbounded_array_items,
        ) < 1:
            raise ValueError("structured generation token policy is invalid")
        if self.baichuan_engine_mode != "v1" or self.baichuan_structured_output_backend != "auto":
            raise ValueError("Baichuan structured output must use the verified V1 auto path")
        if not self.baichuan_trust_remote_code or self.baichuan_generation_config != "vllm":
            raise ValueError("Baichuan must use the verified checkpoint/runtime generation configuration")
        if self.medgemma_structured_output_backend != "auto":
            raise ValueError("MedGemma structured output backend must use the verified V1 auto path")
        if self.hulu_attention_impl not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("unsupported Hulu attention implementation")
        if self.enabled:
            expected = Path(self.model_root).as_posix().rstrip("/") + "/"
            for name, value in {
                "baichuan_model_path": self.baichuan_model_path,
                "hulu_model_path": self.hulu_model_path,
                "medgemma_model_path": self.medgemma_model_path,
            }.items():
                if not Path(value).as_posix().startswith(expected):
                    raise ValueError(f"{name} must be located below MODEL_ROOT")
            for name, value in {
                "baichuan_vllm_bin": self.baichuan_vllm_bin,
                "baichuan_python": self.baichuan_python,
                "hulu_python": self.hulu_python,
                "medgemma_vllm_bin": self.medgemma_vllm_bin,
            }.items():
                if not (Path(value).is_absolute() or PurePosixPath(value).is_absolute()):
                    raise ValueError(f"{name} must be an absolute executable path")

    @property
    def baichuan_health_url(self) -> str:
        return f"http://{self.baichuan_host}:{self.baichuan_port}/health"

    @property
    def baichuan_base_url(self) -> str:
        return f"http://{self.baichuan_host}:{self.baichuan_port}/v1"

    @property
    def medgemma_health_url(self) -> str:
        return f"http://{self.medgemma_host}:{self.medgemma_port}/health"

    @property
    def medgemma_base_url(self) -> str:
        return f"http://{self.medgemma_host}:{self.medgemma_port}/v1"

    def deployment_for_role(self, role: str) -> ModelDeploymentConfig:
        """Resolve a logical role without leaking deployment details upstream."""

        normalized = role.strip().lower()
        if normalized in {"planner", "replanner", "prompt_composer", "fusion", "report"}:
            return ModelDeploymentConfig(
                role=normalized, model_path=self.baichuan_model_path,
                served_model_name=self.baichuan_served_model_name, backend="vllm_openai",
                host=self.baichuan_host, port=self.baichuan_port, gpu_id=self.gpu_id,
                dtype=self.baichuan_dtype, quantization=self.baichuan_quantization,
                max_model_len=self.baichuan_max_model_len, max_output_tokens=self.baichuan_max_output_tokens,
                timeout_seconds=self.baichuan_timeout_seconds,
                healthcheck_url=self.baichuan_health_url, executable=self.baichuan_vllm_bin,
            )
        if normalized == "vision":
            return ModelDeploymentConfig(
                role=normalized, model_path=self.hulu_model_path, served_model_name=self.hulu_served_model_name,
                backend="local_transformers", host="127.0.0.1", port=None, gpu_id=self.gpu_id,
                dtype=self.hulu_dtype, quantization=self.hulu_quantization,
                max_model_len=self.hulu_position_window_tokens, max_output_tokens=self.hulu_max_output_tokens,
                timeout_seconds=self.hulu_task_timeout_seconds,
                healthcheck_url=None, executable=self.hulu_python,
            )
        if normalized == "knowledge":
            return ModelDeploymentConfig(
                role=normalized, model_path=self.medgemma_model_path,
                served_model_name=self.medgemma_served_model_name, backend="vllm_openai",
                host=self.medgemma_host, port=self.medgemma_port, gpu_id=self.gpu_id,
                dtype=self.medgemma_dtype, quantization=self.medgemma_quantization,
                max_model_len=self.medgemma_max_model_len, max_output_tokens=self.medgemma_max_output_tokens,
                timeout_seconds=self.medgemma_timeout_seconds,
                healthcheck_url=self.medgemma_health_url, executable=self.medgemma_vllm_bin,
            )
        raise ValueError(f"MODEL_ROLE_UNSUPPORTED:{role}")

    @classmethod
    def from_env(cls) -> "ModelSchedulingConfig":
        root = os.environ.get("MODEL_ROOT", MODEL_ROOT).rstrip("/")
        return cls(
            enabled=_env_bool("MODEL_SCHEDULING_ENABLED", False),
            single_gpu_mode=_env_bool("SINGLE_GPU_MODE", True),
            gpu_id=int(os.environ.get("MODEL_GPU_ID", "0")),
            model_root=root,
            baichuan_model_path=os.environ.get("BAICHUAN_MODEL_PATH", f"{root}/Baichuan-M2-32B-GPTQ-Int4"),
            baichuan_vllm_bin=os.environ.get("BAICHUAN_VLLM_BIN", "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/vllm"),
            baichuan_python=os.environ.get("BAICHUAN_PYTHON", "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/python"),
            baichuan_host=os.environ.get("BAICHUAN_HOST", "127.0.0.1"),
            baichuan_port=int(os.environ.get("BAICHUAN_PORT", "8001")),
            baichuan_served_model_name=os.environ.get("BAICHUAN_SERVED_MODEL_NAME", "baichuan-m2-32b"),
            baichuan_target_total_window_tokens=int(os.environ.get("BAICHUAN_TARGET_TOTAL_WINDOW_TOKENS", "131072")),
            baichuan_max_model_len=int(os.environ.get("BAICHUAN_MAX_MODEL_LEN", "65536")),
            baichuan_validation_status=os.environ.get("BAICHUAN_VALIDATION_STATUS", "VLLM_0_11_2_GPTQ_MARLIN_65536_STRUCTURED_EOS_VERIFIED_TARGET_131072_UNSUPPORTED_SINGLE_GPU"),
            baichuan_max_output_tokens=int(os.environ.get("BAICHUAN_MAX_OUTPUT_TOKENS", "131072")),
            baichuan_gpu_memory_utilization=float(os.environ.get("BAICHUAN_GPU_MEMORY_UTILIZATION", "0.90")),
            baichuan_dtype=os.environ.get("BAICHUAN_DTYPE", "auto"),
            baichuan_quantization=os.environ.get("BAICHUAN_QUANTIZATION") or "gptq_marlin",
            baichuan_timeout_seconds=int(os.environ.get("BAICHUAN_TIMEOUT_SECONDS", "600")),
            hulu_model_path=os.environ.get("HULU_MODEL_PATH", f"{root}/Hulu-Med-14B"),
            hulu_served_model_name=os.environ.get("HULU_SERVED_MODEL_NAME", "hulu-med-14b"),
            hulu_python=os.environ.get("HULU_PYTHON", "/home/linzihao/.conda/envs/hulumed/bin/python"),
            hulu_nii_num_slices=int(os.environ.get("HULU_NII_NUM_SLICES", "64")),
            hulu_nii_axis=int(os.environ.get("HULU_NII_AXIS", "2")),
            hulu_attention_impl=os.environ.get("HULU_ATTENTION_IMPL", "sdpa"),
            hulu_target_position_window_tokens=int(os.environ.get("HULU_TARGET_POSITION_WINDOW_TOKENS", "40960")),
            hulu_position_window_tokens=int(os.environ.get("HULU_POSITION_WINDOW_TOKENS", "40960")),
            hulu_validation_status=os.environ.get("HULU_VALIDATION_STATUS", "PROCESSOR_AND_SHORT_GENERATION_VERIFIED_FULL_WINDOW_NOT_STRESS_TESTED"),
            hulu_max_output_tokens=int(os.environ.get("HULU_MAX_OUTPUT_TOKENS", "40960")),
            hulu_preprocessor_max_input_tokens=int(os.environ.get("HULU_PREPROCESSOR_MAX_INPUT_TOKENS", "40960")),
            hulu_legacy_preprocessor_limit_tokens=int(os.environ.get("HULU_LEGACY_PREPROCESSOR_LIMIT_TOKENS", "16384")),
            hulu_task_timeout_seconds=int(os.environ.get("HULU_TASK_TIMEOUT_SECONDS", "600")),
            hulu_oom_retry_count=int(os.environ.get("HULU_OOM_RETRY_COUNT", "1")),
            hulu_oom_fallback_slices=int(os.environ.get("HULU_OOM_FALLBACK_SLICES", "32")),
            hulu_dtype=os.environ.get("HULU_DTYPE", "bfloat16"),
            hulu_quantization=os.environ.get("HULU_QUANTIZATION") or None,
            medgemma_model_path=os.environ.get("MEDGEMMA_MODEL_PATH", f"{root}/MedGemma-27B-GPTQ-INT4"),
            medgemma_vllm_bin=os.environ.get(
                "MEDGEMMA_VLLM_BIN", "/mnt/sharedisk/linzihao/runtime/envs/medgemma/bin/vllm"
            ),
            medgemma_host=os.environ.get("MEDGEMMA_HOST", "127.0.0.1"),
            medgemma_port=int(os.environ.get("MEDGEMMA_PORT", "8002")),
            medgemma_served_model_name=os.environ.get("MEDGEMMA_SERVED_MODEL_NAME", "medgemma-27b"),
            medgemma_target_total_window_tokens=int(os.environ.get("MEDGEMMA_TARGET_TOTAL_WINDOW_TOKENS", "131072")),
            medgemma_max_model_len=int(os.environ.get("MEDGEMMA_MAX_MODEL_LEN", "131072")),
            medgemma_validation_status=os.environ.get("MEDGEMMA_VALIDATION_STATUS", "SERVICE_START_AND_SHORT_EOS_VERIFIED_FULL_WINDOW_NOT_STRESS_TESTED"),
            medgemma_max_output_tokens=int(os.environ.get("MEDGEMMA_MAX_OUTPUT_TOKENS", "8192")),
            medgemma_gpu_memory_utilization=float(os.environ.get("MEDGEMMA_GPU_MEMORY_UTILIZATION", "0.85")),
            medgemma_dtype=os.environ.get("MEDGEMMA_DTYPE", "auto"),
            medgemma_quantization=os.environ.get("MEDGEMMA_QUANTIZATION") or "compressed-tensors",
            medgemma_timeout_seconds=int(os.environ.get("MEDGEMMA_TIMEOUT_SECONDS", "600")),
            structured_safety_margin_tokens=int(os.environ.get("STRUCTURED_SAFETY_MARGIN_TOKENS", "512")),
            structured_minimum_output_tokens=int(os.environ.get("STRUCTURED_MINIMUM_OUTPUT_TOKENS", "1")),
            structured_max_unbounded_string_characters=int(os.environ.get("STRUCTURED_MAX_UNBOUNDED_STRING_CHARACTERS", "4096")),
            structured_max_unbounded_array_items=int(os.environ.get("STRUCTURED_MAX_UNBOUNDED_ARRAY_ITEMS", "64")),
            baichuan_engine_mode=os.environ.get("BAICHUAN_ENGINE_MODE", "v1"),
            baichuan_structured_output_backend=os.environ.get("BAICHUAN_STRUCTURED_OUTPUT_BACKEND", "auto"),
            baichuan_trust_remote_code=_env_bool("BAICHUAN_TRUST_REMOTE_CODE", True),
            baichuan_generation_config=os.environ.get("BAICHUAN_GENERATION_CONFIG", "vllm"),
            baichuan_disable_log_requests=_env_bool("BAICHUAN_DISABLE_LOG_REQUESTS", True),
            medgemma_structured_output_backend=os.environ.get("MEDGEMMA_STRUCTURED_OUTPUT_BACKEND", "auto"),
            model_start_timeout_seconds=int(os.environ.get("MODEL_START_TIMEOUT_SECONDS", "600")),
            model_stop_timeout_seconds=int(os.environ.get("MODEL_STOP_TIMEOUT_SECONDS", "90")),
            gpu_free_timeout_seconds=int(os.environ.get("GPU_FREE_TIMEOUT_SECONDS", "600")),
            gpu_free_threshold_mb=int(os.environ.get("GPU_FREE_THRESHOLD_MB", "1024")),
            state_root=os.environ.get("AGENT_STATE_ROOT", "data/runtime/agent_state"),
            scheduler_lock_path=os.environ.get("MODEL_SCHEDULER_LOCK_PATH", "data/runtime/model_scheduler/gpu.lock"),
            model_log_root=os.environ.get("MODEL_LOG_ROOT", "data/runtime/model_scheduler/logs"),
        )


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}
