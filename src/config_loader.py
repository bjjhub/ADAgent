from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from src.errors import ConfigError


CONFIG_FILES = (
    "settings.yaml", "models.yaml", "tools.yaml", "paths.yaml", "single_case.yaml", "batch.yaml", "prompts.yaml",
    "regions.yaml", "display.yaml",
)
SECRET_WORDS = ("secret", "password", "token", "api_key", "credential")
SAFE_TOKEN_CONFIG_KEYS = frozenset({
    "target_total_window_tokens",
    "target_position_window_tokens",
    "verified_effective_total_window_tokens",
    "verified_effective_position_window_tokens",
    "output_limit_tokens",
    "preprocessor_max_input_tokens",
    "legacy_preprocessor_limit_tokens",
    "safety_margin_tokens",
    "minimum_output_tokens",
    "require_model_tokenizer",
})
ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_project_config(project_root: Path, *, mode_override: str | None = None, run_name: str | None = None) -> dict[str, Any]:
    config_dir = project_root / "config"
    merged: dict[str, Any] = {}
    for name in CONFIG_FILES:
        path = config_dir / name
        if not path.is_file():
            raise ConfigError("CONFIG_FILE_MISSING", f"缺少配置文件: {path}", location=str(path))
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            raise ConfigError("CONFIG_PARSE_FAILED", f"无法解析 {path}: {exc}", location=str(path)) from exc
        if not isinstance(payload, dict):
            raise ConfigError("CONFIG_ROOT_INVALID", f"配置根节点必须是对象: {path}", location=str(path))
        merged = _merge(merged, payload)
    merged = _expand_env(merged)
    merged["project_root"] = str(project_root)
    if mode_override:
        merged.setdefault("runtime", {})["mode"] = mode_override
    if run_name:
        merged.setdefault("runtime", {})["run_name"] = run_name
    validate_config(merged)
    return merged


def validate_config(config: dict[str, Any]) -> None:
    mode = config.get("runtime", {}).get("mode")
    if mode not in {"single", "batch"}:
        raise ConfigError("RUN_MODE_INVALID", "runtime.mode 必须是 single 或 batch", location="config/settings.yaml:runtime.mode")
    workflow = config.get("workflow", {})
    positive_workflow_keys = ("max_rounds", "max_tool_calls", "max_actions_per_round", "max_reflection_calls", "no_progress_rounds_before_review")
    for key in positive_workflow_keys:
        if int(workflow.get(key, 0)) < 1:
            raise ConfigError("WORKFLOW_BUDGET_INVALID", f"workflow.{key} 必须大于 0", location=f"config/settings.yaml:workflow.{key}")
    for key in ("model_schema_repair_attempts", "transient_retry_attempts"):
        if int(workflow.get(key, -1)) < 0:
            raise ConfigError("WORKFLOW_RETRY_INVALID", f"workflow.{key} 不能为负数", location=f"config/settings.yaml:workflow.{key}")
    context = config.get("context", {})
    if int(context.get("recent_full_rounds", -1)) < 0 or not 0 < float(context.get("summarize_at_input_fraction", 0)) <= 1:
        raise ConfigError("CONTEXT_POLICY_INVALID", "上下文保留轮数或摘要触发比例无效", location="config/settings.yaml:context")
    backend = config.get("tools", {}).get("backend")
    if backend not in {"remote_quantitative", "command_service"}:
        raise ConfigError("TOOL_BACKEND_INVALID", f"不支持的 tools.backend: {backend}", location="config/tools.yaml:tools.backend")
    if backend == "remote_quantitative":
        quantitative = config.get("tools", {}).get("remote_quantitative", {})
        for key in ("job_timeout_seconds", "max_download_bytes"):
            if float(quantitative.get(key, 0)) <= 0:
                raise ConfigError("REMOTE_QUANTITATIVE_CONFIG_INVALID", f"{key} 必须大于 0", location=f"config/tools.yaml:tools.remote_quantitative.{key}")
        models_for_tools = config.get("models", {})
        if not models_for_tools.get("enabled") or models_for_tools.get("backend") != "workbench_remote":
            raise ConfigError("REMOTE_QUANTITATIVE_MODEL_BACKEND_REQUIRED", "remote_quantitative 必须复用已启用的 workbench_remote 控制面", location="config/models.yaml:models")
    from src.skill_registry import WorkbenchSkillRegistry
    WorkbenchSkillRegistry(config)
    models = config.get("models", {})
    if models.get("enabled") and not str(models.get("base_url") or "").strip():
        raise ConfigError("MODEL_BASE_URL_REQUIRED", "启用模型后 models.base_url 不能为空", location="config/models.yaml:models.base_url")
    for key in ("request_timeout_seconds", "job_timeout_seconds", "poll_interval_seconds"):
        if float(models.get(key, 0)) <= 0:
            raise ConfigError("MODEL_TIMEOUT_INVALID", f"models.{key} 必须大于 0", location=f"config/models.yaml:models.{key}")
    output_policy = models.get("output_policy", {})
    if output_policy.get("strategy") != "STAGE_AWARE":
        raise ConfigError("MODEL_OUTPUT_POLICY_INVALID", "models.output_policy.strategy 必须是 STAGE_AWARE", location="config/models.yaml:models.output_policy.strategy")
    if int(output_policy.get("safety_margin_tokens", -1)) < 0 or int(output_policy.get("minimum_output_tokens", 0)) < 1:
        raise ConfigError("MODEL_OUTPUT_POLICY_INVALID", "动态输出安全余量或最低输出配置无效", location="config/models.yaml:models.output_policy")
    if not output_policy.get("require_model_tokenizer", False) or output_policy.get("allow_post_generation_truncation", True):
        raise ConfigError("MODEL_OUTPUT_POLICY_UNSAFE", "必须使用模型 tokenizer 且禁止生成后硬截断", location="config/models.yaml:models.output_policy")
    schema_limits = output_policy.get("schema_limits", {})
    if min(
        int(schema_limits.get("max_unbounded_string_characters", 0)),
        int(schema_limits.get("max_unbounded_array_items", 0)),
    ) < 1:
        raise ConfigError("MODEL_SCHEMA_LIMIT_INVALID", "无边界 JSON string/array 的默认上限必须为正数", location="config/models.yaml:models.output_policy.schema_limits")
    required_dynamic_purposes = {
        "BACKGROUND", "PLANNER_STEP", "REFLECTION", "CONTEXT_SUMMARY",
        "MEDICAL_EXPLANATION", "FINAL_DECISION",
    }
    configured_dynamic_purposes = {
        str(value).strip().upper() for value in output_policy.get("applies_to_purposes", ())
    }
    missing_dynamic_purposes = sorted(required_dynamic_purposes - configured_dynamic_purposes)
    if missing_dynamic_purposes:
        raise ConfigError(
            "MODEL_DYNAMIC_PURPOSE_MISSING",
            f"以下阶段未纳入动态输出策略: {missing_dynamic_purposes}",
            location="config/models.yaml:models.output_policy.applies_to_purposes",
        )
    route_config = models.get("remote", {}).get("purpose_routes", {})
    routed_purposes = {
        str(value).strip().upper()
        for values in route_config.values()
        for value in (values if isinstance(values, list) else ())
    }
    missing_routes = sorted(configured_dynamic_purposes - routed_purposes)
    if missing_routes:
        raise ConfigError(
            "MODEL_PURPOSE_ROUTE_MISSING",
            f"以下动态阶段没有远端路由: {missing_routes}",
            location="config/models.yaml:models.remote.purpose_routes",
        )
    prompt_keys = {"background", "planner_step", "reflection", "hulu_observe", "medgemma_explain", "final_decision", "context_summary"}
    prompts = config.get("prompts", {})
    missing_prompts = sorted(key for key in prompt_keys if not str(prompts.get(key) or "").strip())
    if missing_prompts:
        raise ConfigError("MODEL_PROMPT_MISSING", f"缺少 Workbench 提示词: {missing_prompts}", location="config/prompts.yaml:prompts")
    remote_runtime = config.get("remote_runtime", {})
    if remote_runtime:
        if not 1 <= int(remote_runtime.get("bind_port", 0)) <= 65535:
            raise ConfigError("REMOTE_RUNTIME_PORT_INVALID", "remote_runtime.bind_port 必须在 1..65535", location="config/models.yaml:remote_runtime.bind_port")
        if int(remote_runtime.get("gpu_id", -1)) < 0:
            raise ConfigError("REMOTE_RUNTIME_GPU_INVALID", "remote_runtime.gpu_id 不能为负数", location="config/models.yaml:remote_runtime.gpu_id")
        quantitative_runtime = remote_runtime.get("quantitative", {})
        required_quantitative_paths = ("package_root", "artifact_root", "roi95_mapping_path", "freesurfer_license_path", "profiles_path")
        if any(not str(quantitative_runtime.get(key) or "").strip() for key in required_quantitative_paths):
            raise ConfigError("REMOTE_QUANTITATIVE_PATH_REQUIRED", "远端定量包、产物、ROI95、license 和 profile 路径必须完整配置", location="config/models.yaml:remote_runtime.quantitative")
        if quantitative_runtime.get("fastsurfer_device") != "cuda:0" or int(remote_runtime.get("gpu_id", -1)) != 0:
            raise ConfigError("REMOTE_QUANTITATIVE_GPU0_REQUIRED", "FastSurfer 和模型调度必须统一使用 GPU0", location="config/models.yaml:remote_runtime.quantitative.fastsurfer_device")
        if min(int(quantitative_runtime.get("fastsurfer_threads", 0)), int(quantitative_runtime.get("timeout_seconds", 0))) <= 0:
            raise ConfigError("REMOTE_QUANTITATIVE_LIMIT_INVALID", "FastSurfer 线程数和定量超时必须为正数", location="config/models.yaml:remote_runtime.quantitative")
        for role in ("baichuan", "medgemma"):
            ratio = float(remote_runtime.get(role, {}).get("gpu_memory_utilization", 0))
            if not 0 < ratio <= 1:
                raise ConfigError("REMOTE_RUNTIME_MEMORY_INVALID", f"{role}.gpu_memory_utilization 必须在 (0,1]", location=f"config/models.yaml:remote_runtime.{role}")
        attention = remote_runtime.get("hulu", {}).get("attention_impl")
        if attention not in {"sdpa", "eager", "flash_attention_2"}:
            raise ConfigError("HULU_ATTENTION_INVALID", "Hulu attention_impl 必须是 sdpa/eager/flash_attention_2", location="config/models.yaml:remote_runtime.hulu.attention_impl")
        generation = remote_runtime.get("structured_generation", {})
        if generation.get("strategy") != "STAGE_AWARE" or int(generation.get("minimum_output_tokens", 0)) < 1:
            raise ConfigError("REMOTE_OUTPUT_POLICY_INVALID", "远端结构化生成策略无效", location="config/models.yaml:remote_runtime.structured_generation")
        if int(generation.get("safety_margin_tokens", -1)) < 0 or not generation.get("require_model_tokenizer", False):
            raise ConfigError("REMOTE_TOKEN_ACCOUNTING_INVALID", "远端必须配置有效安全余量并使用真实 tokenizer", location="config/models.yaml:remote_runtime.structured_generation")
        remote_schema_limits = generation.get("schema_limits", {})
        if min(
            int(remote_schema_limits.get("max_unbounded_string_characters", 0)),
            int(remote_schema_limits.get("max_unbounded_array_items", 0)),
        ) < 1:
            raise ConfigError("REMOTE_SCHEMA_LIMIT_INVALID", "远端无边界 JSON string/array 的默认上限必须为正数", location="config/models.yaml:remote_runtime.structured_generation.schema_limits")
        for role in ("baichuan", "medgemma"):
            role_config = remote_runtime.get(role, {})
            target_window = int(role_config.get("target_total_window_tokens", 0))
            window = int(role_config.get("verified_effective_total_window_tokens", 0))
            output_limit = int(role_config.get("output_limit_tokens", 0))
            if target_window < 1 or window < 1 or window > target_window or output_limit < 1:
                raise ConfigError("MODEL_WINDOW_CONFIG_INVALID", f"{role} 窗口或输出上限无效", location=f"config/models.yaml:remote_runtime.{role}")
            if role == "baichuan" and (
                role_config.get("engine_mode") != "v1"
                or role_config.get("structured_output_backend") != "auto"
                or role_config.get("quantization") != "gptq_marlin"
                or not role_config.get("trust_remote_code", False)
                or role_config.get("generation_config") != "vllm"
            ):
                raise ConfigError(
                    "REMOTE_GUIDED_DECODING_UNSAFE",
                    "baichuan 必须使用已验证的 vLLM V1、gptq_marlin、auto guided_json 和 vllm generation config",
                    location=f"config/models.yaml:remote_runtime.{role}.structured_output_backend",
                )
            if role == "medgemma" and role_config.get("structured_output_backend") != "auto":
                raise ConfigError(
                    "REMOTE_GUIDED_DECODING_UNSAFE",
                    "medgemma 必须保持已验证的 V1 auto 结构化输出后端",
                    location="config/models.yaml:remote_runtime.medgemma.structured_output_backend",
                )
        hulu = remote_runtime.get("hulu", {})
        target_position_window = int(hulu.get("target_position_window_tokens", 0))
        position_window = int(hulu.get("verified_effective_position_window_tokens", 0))
        preprocessor_limit = int(hulu.get("preprocessor_max_input_tokens", 0))
        legacy_limit = int(hulu.get("legacy_preprocessor_limit_tokens", 0))
        hulu_output_limit = int(hulu.get("output_limit_tokens", 0))
        if min(target_position_window, position_window, preprocessor_limit, legacy_limit, hulu_output_limit) < 1:
            raise ConfigError("HULU_WINDOW_CONFIG_INVALID", "Hulu 窗口配置必须为正数", location="config/models.yaml:remote_runtime.hulu")
        if position_window > target_position_window or preprocessor_limit > target_position_window:
            raise ConfigError("HULU_WINDOW_CONFIG_INVALID", "Hulu 有效窗口/预处理上限不能超过目标位置窗口", location="config/models.yaml:remote_runtime.hulu")


def resolve_path(project_root: Path, raw: str | None, *, allow_empty: bool = True) -> Path | None:
    if raw is None or str(raw).strip() == "":
        if allow_empty:
            return None
        raise ConfigError("PATH_REQUIRED", "必填路径为空")
    value = Path(os.path.expandvars(str(raw).strip()))
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def redacted_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    def clean(value: Any, key: str = "") -> Any:
        normalized_key = key.lower()
        if normalized_key not in SAFE_TOKEN_CONFIG_KEYS and any(word in normalized_key for word in SECRET_WORDS):
            return "***REDACTED***" if value else ""
        if isinstance(value, dict):
            return {str(k): clean(v, str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    return clean(config)
