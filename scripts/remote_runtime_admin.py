"""Workbench GPU 推理节点运维入口；所有参数来自 config/models.yaml。"""

from __future__ import annotations

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
from src.config_loader import load_project_config
from src.model_gateway import StructuredModelGateway


def _server_env(config: dict) -> dict[str, str]:
    value = config["remote_runtime"]
    baichuan, hulu, medgemma = value["baichuan"], value["hulu"], value["medgemma"]
    quantitative = value["quantitative"]
    pairs = {
        "MODEL_SCHEDULING_ENABLED": value["enabled"], "SINGLE_GPU_MODE": value["single_gpu_mode"],
        "MODEL_GPU_ID": value["gpu_id"], "MODEL_ROOT": value["model_root"], "REMOTE_RUNTIME_ROOT": value["runtime_root"],
        "REMOTE_RUNTIME_HOST": value["bind_host"], "REMOTE_RUNTIME_PORT": value["bind_port"],
        "REMOTE_RUNTIME_JOB_RETENTION_SECONDS": value["job_retention_seconds"], "REMOTE_RUNTIME_MAX_UPLOAD_BYTES": value["max_upload_bytes"],
        "MODEL_START_TIMEOUT_SECONDS": value["model_start_timeout_seconds"], "MODEL_STOP_TIMEOUT_SECONDS": value["model_stop_timeout_seconds"],
        "GPU_FREE_TIMEOUT_SECONDS": value["gpu_free_timeout_seconds"], "GPU_FREE_THRESHOLD_MB": value["gpu_free_threshold_mb"],
        "MODEL_SCHEDULER_LOCK_PATH": value["scheduler_lock_path"], "MODEL_LOG_ROOT": value["model_log_root"], "AGENT_STATE_ROOT": value["state_root"],
        "REMOTE_RUNTIME_ARTIFACT_ROOT": quantitative["artifact_root"],
        "REMOTE_QUANTITATIVE_PACKAGE_ROOT": quantitative["package_root"],
        "REMOTE_QUANTITATIVE_ROI95_MAPPING_PATH": quantitative["roi95_mapping_path"],
        "REMOTE_QUANTITATIVE_FREESURFER_LICENSE_PATH": quantitative["freesurfer_license_path"],
        "REMOTE_QUANTITATIVE_PROFILES_PATH": quantitative["profiles_path"],
        "REMOTE_QUANTITATIVE_FASTSURFER_IMAGE": quantitative["fastsurfer_image"],
        "REMOTE_QUANTITATIVE_ANTS_IMAGE": quantitative["ants_image"],
        "REMOTE_QUANTITATIVE_FASTSURFER_DEVICE": quantitative["fastsurfer_device"],
        "REMOTE_QUANTITATIVE_FASTSURFER_THREADS": quantitative["fastsurfer_threads"],
        "REMOTE_QUANTITATIVE_FASTSURFER_CONTAINER_USER": quantitative["fastsurfer_container_user"],
        "REMOTE_QUANTITATIVE_TIMEOUT_SECONDS": quantitative["timeout_seconds"],
        "STRUCTURED_SAFETY_MARGIN_TOKENS": value["structured_generation"]["safety_margin_tokens"],
        "STRUCTURED_MINIMUM_OUTPUT_TOKENS": value["structured_generation"]["minimum_output_tokens"],
        "STRUCTURED_MAX_UNBOUNDED_STRING_CHARACTERS": value["structured_generation"]["schema_limits"]["max_unbounded_string_characters"],
        "STRUCTURED_MAX_UNBOUNDED_ARRAY_ITEMS": value["structured_generation"]["schema_limits"]["max_unbounded_array_items"],
        "BAICHUAN_ENGINE_MODE": baichuan["engine_mode"],
        "BAICHUAN_STRUCTURED_OUTPUT_BACKEND": baichuan["structured_output_backend"],
        "BAICHUAN_TRUST_REMOTE_CODE": baichuan["trust_remote_code"],
        "BAICHUAN_GENERATION_CONFIG": baichuan["generation_config"],
        "BAICHUAN_DISABLE_LOG_REQUESTS": baichuan["disable_log_requests"],
        "MEDGEMMA_STRUCTURED_OUTPUT_BACKEND": medgemma["structured_output_backend"],
        "BAICHUAN_MODEL_PATH": baichuan["model_path"], "BAICHUAN_VLLM_BIN": baichuan["vllm_bin"],
        "BAICHUAN_PYTHON": baichuan["python"], "BAICHUAN_HOST": baichuan["host"], "BAICHUAN_PORT": baichuan["port"],
        "BAICHUAN_SERVED_MODEL_NAME": baichuan["served_model_name"],
        "BAICHUAN_TARGET_TOTAL_WINDOW_TOKENS": baichuan["target_total_window_tokens"],
        "BAICHUAN_MAX_MODEL_LEN": baichuan["verified_effective_total_window_tokens"],
        "BAICHUAN_VALIDATION_STATUS": baichuan["validation_status"],
        "BAICHUAN_MAX_OUTPUT_TOKENS": baichuan["output_limit_tokens"],
        "BAICHUAN_GPU_MEMORY_UTILIZATION": baichuan["gpu_memory_utilization"], "BAICHUAN_DTYPE": baichuan["dtype"],
        "BAICHUAN_QUANTIZATION": baichuan["quantization"], "BAICHUAN_TIMEOUT_SECONDS": baichuan["timeout_seconds"],
        "HULU_MODEL_PATH": hulu["model_path"], "HULU_SERVED_MODEL_NAME": hulu["served_model_name"], "HULU_PYTHON": hulu["python"],
        "HULU_NII_NUM_SLICES": hulu["nii_num_slices"], "HULU_NII_AXIS": hulu["nii_axis"], "HULU_ATTENTION_IMPL": hulu["attention_impl"],
        "HULU_TARGET_POSITION_WINDOW_TOKENS": hulu["target_position_window_tokens"],
        "HULU_POSITION_WINDOW_TOKENS": hulu["verified_effective_position_window_tokens"],
        "HULU_VALIDATION_STATUS": hulu["validation_status"],
        "HULU_MAX_OUTPUT_TOKENS": hulu["output_limit_tokens"],
        "HULU_PREPROCESSOR_MAX_INPUT_TOKENS": hulu["preprocessor_max_input_tokens"],
        "HULU_LEGACY_PREPROCESSOR_LIMIT_TOKENS": hulu["legacy_preprocessor_limit_tokens"],
        "HULU_TASK_TIMEOUT_SECONDS": hulu["task_timeout_seconds"], "HULU_OOM_RETRY_COUNT": hulu["oom_retry_count"],
        "HULU_OOM_FALLBACK_SLICES": hulu["oom_fallback_slices"], "HULU_DTYPE": hulu["dtype"], "HULU_QUANTIZATION": hulu["quantization"],
        "MEDGEMMA_MODEL_PATH": medgemma["model_path"], "MEDGEMMA_VLLM_BIN": medgemma["vllm_bin"],
        "MEDGEMMA_HOST": medgemma["host"], "MEDGEMMA_PORT": medgemma["port"],
        "MEDGEMMA_SERVED_MODEL_NAME": medgemma["served_model_name"],
        "MEDGEMMA_TARGET_TOTAL_WINDOW_TOKENS": medgemma["target_total_window_tokens"],
        "MEDGEMMA_MAX_MODEL_LEN": medgemma["verified_effective_total_window_tokens"],
        "MEDGEMMA_VALIDATION_STATUS": medgemma["validation_status"],
        "MEDGEMMA_MAX_OUTPUT_TOKENS": medgemma["output_limit_tokens"],
        "MEDGEMMA_GPU_MEMORY_UTILIZATION": medgemma["gpu_memory_utilization"], "MEDGEMMA_DTYPE": medgemma["dtype"],
        "MEDGEMMA_QUANTIZATION": medgemma["quantization"], "MEDGEMMA_TIMEOUT_SECONDS": medgemma["timeout_seconds"],
    }
    return {key: "" if item is None else str(item).lower() if isinstance(item, bool) else str(item) for key, item in pairs.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="ADagent 远程 GPU 推理节点检查和运维")
    parser.add_argument("action", choices=("status", "print-env", "start", "stop"))
    args = parser.parse_args()
    config = load_project_config(PROJECT_ROOT)
    if args.action == "status":
        probe_config = deepcopy(config)
        probe_config["models"]["enabled"] = True
        probe_config["models"]["request_timeout_seconds"] = min(float(probe_config["models"]["request_timeout_seconds"]), 5.0)
        result = StructuredModelGateway(probe_config, PROJECT_ROOT / "data" / "runtime" / "admin_checks").health()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("status") in {"AVAILABLE", "DISABLED"} else 1
    if args.action == "print-env":
        for key, value in _server_env(config).items():
            print(f"export {key}={json.dumps(value)}")
        print("# API token intentionally omitted; set REMOTE_INFERENCE_API_TOKEN from a server secret.")
        return 0
    command = config["remote_runtime"]["operations"].get(f"{args.action}_command") or []
    if not command:
        print(f"{args.action}_command 未配置；未执行任何进程操作。")
        return 2
    completed = subprocess.run([str(item) for item in command], shell=False, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
