"""Server-side GPU runner for Baichuan structured generation and Hulu batches."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

from remote_runtime.coordinator import RemoteJobFailure
from remote_runtime.model_config import ModelSchedulingConfig
from remote_runtime.model_manager import ModelManager
from remote_runtime.config import RemoteRuntimeConfig
from remote_runtime.quantitative_runner import run_quantitative_pipeline
from remote_runtime.structured_diagnostics import (
    StructuredRuntimeError,
    preflight_structured_payload,
)

LOGGER = logging.getLogger(__name__)



class GpuInferenceRunner:
    def __init__(self, *, runtime_config: RemoteRuntimeConfig) -> None:
        base = ModelSchedulingConfig.from_env()
        model_config = replace(
            base,
            enabled=True,
            scheduler_lock_path=str(Path(runtime_config.runtime_root) / "gpu.lock"),
            model_log_root=runtime_config.log_root,
            state_root=str(Path(runtime_config.runtime_root) / "server_state"),
        )
        self.runtime_config = runtime_config
        self.model_manager = ModelManager(model_config)
        self._http = httpx.AsyncClient(
            base_url=f"{model_config.baichuan_base_url}/",
            timeout=float(model_config.baichuan_timeout_seconds),
        )
        self._knowledge_http = httpx.AsyncClient(
            base_url=f"{model_config.medgemma_base_url}/",
            timeout=float(model_config.medgemma_timeout_seconds),
        )
        self._tokenizers: dict[str, Any] = {}

    async def run(self, *, kind: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if kind == "PLANNER":
            return await self._structured(payload, role="planner")
        if kind == "KNOWLEDGE":
            return await self._structured(payload, role="knowledge")
        if kind == "FUSION":
            return await self._structured(payload, role="fusion")
        if kind == "IMAGING_BATCH":
            return await self._imaging_batch(payload)
        if kind == "QUANTITATIVE":
            return await self._quantitative(payload)
        raise RuntimeError("REMOTE_JOB_KIND_UNSUPPORTED")

    async def status(self) -> Mapping[str, Any]:
        active_model = self.model_manager.get_active_model()
        healthy = await self.model_manager.health_check() if active_model is not None else False
        model_status = self.model_manager.model_status.value
        if active_model is not None and not healthy:
            model_status = "ERROR"
        return {
            "active_model": active_model.value if active_model else None,
            "model_status": model_status,
            "model_healthy": healthy,
            "gpu_id": self.model_manager.config.gpu_id,
            "available_models": ["baichuan", "hulu_med", "medgemma"],
            "quantitative_runtime": {
                "engine": "ad_multimodal_imaging",
                "fastsurfer_device": self.runtime_config.quantitative_fastsurfer_device,
                "external_tools_required": True,
            },
            "token_window_targets": {
                "baichuan": {
                    "target_total_window_tokens": self.model_manager.config.baichuan_target_total_window_tokens,
                    "verified_effective_total_window_tokens": self.model_manager.config.baichuan_max_model_len,
                    "output_limit_tokens": self.model_manager.config.baichuan_max_output_tokens,
                    "validation_status": self.model_manager.config.baichuan_validation_status,
                    "runtime_ready": active_model is not None and active_model.value == "BAICHUAN" and healthy,
                },
                "medgemma": {
                    "target_total_window_tokens": self.model_manager.config.medgemma_target_total_window_tokens,
                    "verified_effective_total_window_tokens": self.model_manager.config.medgemma_max_model_len,
                    "output_limit_tokens": self.model_manager.config.medgemma_max_output_tokens,
                    "validation_status": self.model_manager.config.medgemma_validation_status,
                    "runtime_ready": active_model is not None and active_model.value == "MEDGEMMA" and healthy,
                },
                "hulu_med": {
                    "target_position_window_tokens": self.model_manager.config.hulu_target_position_window_tokens,
                    "verified_effective_position_window_tokens": self.model_manager.config.hulu_position_window_tokens,
                    "preprocessor_max_input_tokens": self.model_manager.config.hulu_preprocessor_max_input_tokens,
                    "legacy_preprocessor_limit_tokens": self.model_manager.config.hulu_legacy_preprocessor_limit_tokens,
                    "output_limit_tokens": self.model_manager.config.hulu_max_output_tokens,
                    "validation_status": self.model_manager.config.hulu_validation_status,
                    "runtime_ready": active_model is not None and active_model.value == "HULU" and healthy,
                },
            },
            "validation_note": "Configured targets are not a full-length hardware validation result.",
        }

    async def shutdown(self) -> None:
        await self._http.aclose()
        await self._knowledge_http.aclose()
        await self.model_manager.shutdown()

    async def _structured(self, payload: Mapping[str, Any], *, role: str = "planner") -> Mapping[str, Any]:
        request_id = str(payload["request_id"])
        async with self.model_manager.execution_lease(case_id=request_id):
            resolver = getattr(self.model_manager.config, "deployment_for_role", None)
            deployment = (
                resolver(role)
                if callable(resolver)
                else SimpleNamespace(
                    served_model_name=self.model_manager.config.baichuan_served_model_name,
                    backend="vllm_openai",
                    base_url=None,
                    max_model_len=self.model_manager.config.baichuan_max_model_len,
                    max_output_tokens=self.model_manager.config.baichuan_max_output_tokens,
                )
            )
            prepared_payload, diagnostics = self._preflight_structured_payload(payload, deployment)
            diagnostics.update(
                {
                    "request_id": request_id,
                    "purpose": str(payload.get("purpose") or "STRUCTURED_GENERATION"),
                    "role": role,
                    "model_name": deployment.served_model_name,
                    "model_version": deployment.served_model_name,
                    "sampling": {
                        "temperature": float(payload.get("temperature") or 0.0),
                        "max_tokens": int(prepared_payload["max_tokens"]),
                        "normal_eos_enabled": True,
                        "structured_output_backend": (
                            self.model_manager.config.medgemma_structured_output_backend
                            if role == "knowledge"
                            else self.model_manager.config.baichuan_structured_output_backend
                        ),
                    },
                    "retry_count": 0,
                    "fallback_used": False,
                    "fallback_source": None,
                }
            )
            try:
                response = await self._call_role(role, prepared_payload, deployment)
            except httpx.TransportError as exc:
                diagnostics["retry_count"] = 1
                LOGGER.warning(
                    "structured_request_recovering role=%s request_id=%s error_type=%s",
                    role,
                    request_id,
                    type(exc).__name__,
                )
                if role == "knowledge":
                    await self.model_manager.restart_knowledge(reason=type(exc).__name__)
                else:
                    await self.model_manager.restart_baichuan(reason=type(exc).__name__)
                try:
                    retry_payload, retry_diagnostics = self._preflight_structured_payload(payload, deployment)
                    diagnostics["retry_token_budget"] = retry_diagnostics
                    diagnostics["sampling"]["max_tokens"] = int(retry_payload["max_tokens"])
                    response = await self._post_structured(retry_payload, role=role, deployment=deployment)
                except httpx.TransportError as retry_exc:
                    diagnostics["transport_error"] = type(retry_exc).__name__
                    code = "REMOTE_TIMEOUT" if isinstance(retry_exc, httpx.TimeoutException) else "REMOTE_UNAVAILABLE"
                    raise StructuredRuntimeError(code, diagnostics) from retry_exc
                except httpx.HTTPStatusError as retry_exc:
                    raise self._http_status_error(retry_exc, diagnostics) from retry_exc
            except httpx.HTTPStatusError as exc:
                raise self._http_status_error(exc, diagnostics) from exc
            try:
                provider = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                diagnostics["provider_response_error"] = f"{type(exc).__name__}: {exc}"
                raise StructuredRuntimeError("STRUCTURE_VALIDATION_FAILED", diagnostics) from exc
            choice: Mapping[str, Any]
            try:
                choice = provider["choices"][0]
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError("message.content is not a string")
            except (KeyError, IndexError, TypeError) as exc:
                diagnostics["provider_response_error"] = f"{type(exc).__name__}: {exc}"
                raise StructuredRuntimeError("STRUCTURE_VALIDATION_FAILED", diagnostics) from exc

            finish_reason = str(choice.get("finish_reason") or "stop")
            usage = provider.get("usage") if isinstance(provider.get("usage"), Mapping) else {}
            diagnostics.update(
                {
                    "finish_reason": finish_reason,
                    "provider_prompt_tokens": _optional_int(usage.get("prompt_tokens")),
                    "actual_output_tokens": _optional_int(usage.get("completion_tokens"))
                    or self._count_text_tokens(deployment, content),
                    "provider_total_tokens": _optional_int(usage.get("total_tokens")),
                    "raw_output_character_count": len(content),
                    "raw_output_tail": content[-256:],
                }
            )
            try:
                data = json.loads(content)
            except json.JSONDecodeError as exc:
                diagnostics["json_parse_error"] = (
                    f"{exc.msg} at line {exc.lineno} column {exc.colno} position {exc.pos}"
                )
                code = "OUTPUT_TRUNCATED" if finish_reason == "length" else "JSON_PARSE_FAILED"
                raise StructuredRuntimeError(code, diagnostics) from exc
            try:
                Draft202012Validator(dict(prepared_payload["schema"])).validate(data)
            except JsonSchemaValidationError as exc:
                diagnostics["structure_validation_error"] = exc.message[:1000]
                diagnostics["structure_validation_path"] = [str(item) for item in exc.absolute_path]
                raise StructuredRuntimeError("STRUCTURE_VALIDATION_FAILED", diagnostics) from exc
            return {
                "data": data,
                "model": str(provider.get("model") or deployment.served_model_name),
                "finish_reason": finish_reason,
                "role": role,
                "backend": deployment.backend,
                "endpoint": deployment.base_url,
                "model_version": deployment.served_model_name,
                "usage": {
                    "prompt_tokens": diagnostics.get("provider_prompt_tokens"),
                    "completion_tokens": diagnostics.get("actual_output_tokens"),
                    "total_tokens": diagnostics.get("provider_total_tokens"),
                },
                "diagnostics": diagnostics,
            }

    def _preflight_structured_payload(
        self,
        payload: Mapping[str, Any],
        deployment: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        max_context = int(deployment.max_model_len)
        max_output = int(deployment.max_output_tokens)
        return preflight_structured_payload(
            payload,
            count_messages=lambda messages: self._count_message_tokens(deployment, messages),
            count_text=lambda text: self._count_text_tokens(deployment, text),
            model_max_context=max_context,
            model_max_output_tokens=max_output,
            safety_margin=self.model_manager.config.structured_safety_margin_tokens,
            minimum_output_tokens=self.model_manager.config.structured_minimum_output_tokens,
            max_unbounded_string_characters=self.model_manager.config.structured_max_unbounded_string_characters,
            max_unbounded_array_items=self.model_manager.config.structured_max_unbounded_array_items,
        )

    def _count_message_tokens(self, deployment: Any, messages: Any) -> int:
        tokenizer = self._tokenizer_for(deployment)
        if tokenizer is None:
            return _approximate_tokens(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))
        try:
            encoded = tokenizer.apply_chat_template(
                list(messages), tokenize=True, add_generation_prompt=True
            )
            return _encoded_length(encoded)
        except Exception:
            return len(tokenizer.encode(json.dumps(messages, ensure_ascii=False), add_special_tokens=True))

    def _count_text_tokens(self, deployment: Any, text: str) -> int:
        tokenizer = self._tokenizer_for(deployment)
        if tokenizer is None:
            return _approximate_tokens(text)
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _tokenizer_for(self, deployment: Any) -> Any | None:
        injected = getattr(self, "_tokenizer_override", None)
        if injected is not None:
            return injected
        # Unit harnesses construct the runner without runtime_config. Production
        # always loads the tokenizer from the configured local model directory.
        if not hasattr(self, "runtime_config"):
            return None
        path = str(getattr(deployment, "model_path", ""))
        cache = getattr(self, "_tokenizers", None)
        if cache is None:
            cache = self._tokenizers = {}
        if path not in cache:
            try:
                from transformers import AutoTokenizer

                cache[path] = AutoTokenizer.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=True,
                )
            except Exception as exc:
                raise StructuredRuntimeError(
                    "REMOTE_UNAVAILABLE",
                    {
                        "component": "TOKENIZER",
                        "model_path_configured": bool(path),
                        "tokenizer_error": type(exc).__name__,
                    },
                ) from exc
        return cache[path]

    @staticmethod
    def _http_status_error(
        exc: httpx.HTTPStatusError,
        diagnostics: Mapping[str, Any],
    ) -> StructuredRuntimeError:
        details = dict(diagnostics)
        response = exc.response
        body = response.text
        details.update(
            {
                "http_status": response.status_code,
                "http_response_body": body[:4096],
            }
        )
        lowered = body.casefold()
        code = (
            "CONTEXT_LIMIT_EXCEEDED"
            if response.status_code == 400
            and any(term in lowered for term in ("context length", "maximum context", "max_model_len", "token"))
            else "REMOTE_UNAVAILABLE"
        )
        return StructuredRuntimeError(code, details)

    async def _call_role(self, role: str, payload: Mapping[str, Any], deployment: Any) -> httpx.Response:
        manager_call = getattr(self.model_manager, "call", None)
        if callable(manager_call):
            return await manager_call(
                role,
                lambda deployment: self._post_structured(payload, role=role, deployment=deployment),
            )
        if role == "knowledge":
            await self.model_manager.switch_to_knowledge()
        else:
            await self.model_manager.switch_to_baichuan()
        return await self._post_structured(
            payload,
            role=role,
            deployment=deployment,
        )

    async def _post_structured(self, payload: Mapping[str, Any], *, role: str, deployment: Any) -> httpx.Response:
        client = self._knowledge_http if role == "knowledge" else self._http
        request_body = {
            "model": deployment.served_model_name,
            "messages": payload["messages"],
            "temperature": payload["temperature"],
            "max_tokens": payload["max_tokens"],
            "guided_json": payload["schema"],
        }
        response = await client.post(
            "chat/completions",
            json=request_body,
        )
        response.raise_for_status()
        return response

    async def _imaging_batch(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        case_id = str(payload["case_id"])
        tasks = [self._worker_task(dict(item)) for item in payload["tasks"]]
        work_root = Path(self.runtime_config.job_root) / "work"
        work_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        async with self.model_manager.execution_lease(case_id=case_id):
            with tempfile.TemporaryDirectory(prefix="hulu-", dir=work_root) as directory:
                root = Path(directory)
                input_path = root / "input.json"
                output_path = root / "output.jsonl"
                ready_path = root / "ready.json"
                input_path.write_text(json.dumps({"tasks": tasks}, ensure_ascii=False), encoding="utf-8")
                await self.model_manager.switch_to_hulu(
                    input_path=input_path,
                    output_path=output_path,
                    ready_path=ready_path,
                )
                try:
                    results = await self._collect_results(
                        expected_ids=[str(item["task_id"]) for item in tasks],
                        output_path=output_path,
                    )
                finally:
                    await self.model_manager.unload_hulu()
        result = _hulu_batch_result(case_id, results)
        if result["completed_count"] == 0:
            raise RemoteJobFailure("HULU_BATCH_FAILED", result=result)
        return result

    async def _quantitative(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        case_id = str(payload["case_id"])
        upload_root = Path(self.runtime_config.upload_root)
        inputs = {
            str(item["modality"]): resolve_upload_path(upload_root, str(item["file_id"]))
            for item in payload["inputs"]
        }
        if any(not path.name.lower().endswith((".nii", ".nii.gz")) for path in inputs.values()):
            raise ValueError("REMOTE_QUANTITATIVE_FORMAT_INVALID")
        async with self.model_manager.execution_lease(case_id=case_id):
            # FastSurfer and the resident language/vision models share GPU 0.
            # The lease stays held until the blocking imaging engine returns.
            await self.model_manager.recover_to_none()
            try:
                return await asyncio.to_thread(
                    run_quantitative_pipeline,
                    runtime_config=self.runtime_config,
                    request_id=str(payload["request_id"]),
                    case_id=case_id,
                    visit_id=str(payload["visit_id"]) if payload.get("visit_id") is not None else None,
                    inputs=inputs,
                    operation=str(payload.get("operation") or "FULL_CASE"),
                    reference_profile=(str(payload["reference_profile"]) if payload.get("reference_profile") else None),
                    requested_regions=[str(value) for value in payload.get("requested_regions") or []],
                )
            finally:
                await self.model_manager.wait_gpu_free()

    def _worker_task(self, task: dict[str, Any]) -> dict[str, Any]:
        upload_root = Path(self.runtime_config.upload_root)
        values = task.pop("inputs", None)
        if values:
            inputs = []
            for value in values:
                item = dict(value)
                file_path = resolve_upload_path(upload_root, str(item.pop("file_id")))
                inputs.append({**item, "image_path": str(file_path)})
            task.pop("file_id", None)
            return {
                **task,
                "image_path": inputs[0]["image_path"],
                "inputs": inputs,
            }
        file_path = resolve_upload_path(upload_root, str(task.pop("file_id")))
        return {**task, "image_path": str(file_path), "inputs": ()}

    async def _collect_results(self, *, expected_ids: list[str], output_path: Path) -> list[dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        consumed = 0
        timeout = self.model_manager.config.hulu_task_timeout_seconds * len(expected_ids) + 30
        deadline = time.monotonic() + timeout
        while len(results) < len(expected_ids) and time.monotonic() < deadline:
            if output_path.is_file():
                text = output_path.read_text(encoding="utf-8")
                lines = text.splitlines()
                if text and not text.endswith("\n"):
                    lines = lines[:-1]
                for line in lines[consumed:]:
                    consumed += 1
                    value = json.loads(line)
                    task_id = str(value.get("task_id") or "")
                    if task_id not in expected_ids or task_id in results:
                        raise RuntimeError("HULU_RESULT_IDENTITY_INVALID")
                    results[task_id] = value
            process = self.model_manager.active_process
            if process is None or process.poll() is not None:
                break
            await asyncio.sleep(0.25)
        failure = "HULU_BATCH_TIMEOUT" if time.monotonic() >= deadline else "HULU_WORKER_RESULT_MISSING"
        for task_id in expected_ids:
            results.setdefault(
                task_id,
                {
                    "task_id": task_id,
                    "status": "failed",
                    "error": failure,
                    "raw_output": None,
                    "parsed_output": None,
                },
            )
        return [results[task_id] for task_id in expected_ids]


def resolve_upload_path(upload_root: Path, file_id: str) -> Path:
    if not file_id.startswith("file_"):
        raise ValueError("REMOTE_FILE_ID_INVALID")
    token = file_id.removeprefix("file_")
    if not 24 <= len(token) <= 96 or any(character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for character in token):
        raise ValueError("REMOTE_FILE_ID_INVALID")
    candidates = tuple(upload_root / f"{file_id}{suffix}" for suffix in (".nii", ".nii.gz", ".png", ".jpg", ".jpeg"))
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise FileNotFoundError("REMOTE_FILE_NOT_FOUND")
    return found[0]


def _hulu_batch_result(case_id: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    completed_count = sum(str(item.get("status") or "").lower() == "completed" for item in results)
    return {
        "case_id": case_id,
        "batch_status": (
            "COMPLETED" if completed_count == len(results)
            else "PARTIAL" if completed_count
            else "FAILED"
        ),
        "completed_count": completed_count,
        "failed_count": len(results) - completed_count,
        "results": results,
    }


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _approximate_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


def _encoded_length(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape):
        return int(shape[-1])
    if isinstance(value, list) and value and isinstance(value[0], list):
        return len(value[0])
    return len(value)
