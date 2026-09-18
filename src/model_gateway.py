from __future__ import annotations

import json
import re
import secrets
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from src.errors import ModelError
from src.io_utils import jsonable, write_json


REMOTE_ARTIFACT_ID = re.compile(r"^artifact_[A-Za-z0-9_-]{24,96}$")


class StructuredModelGateway:
    """结构化模型适配器；支持 OpenAI 兼容接口和 Workbench 远端作业接口。"""

    def __init__(self, config: dict[str, Any], trace_root: Path) -> None:
        self.config = config.get("models", {})
        self.tool_config = config.get("tools", {})
        self.project_root = Path(str(config.get("project_root") or trace_root.resolve().parents[1]))
        self.trace_root = trace_root
        self.calls = 0
        self._uploaded_files: dict[str, dict[str, Any]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("enabled", False))

    def health(self) -> dict[str, Any]:
        if not self.enabled:
            return {"status": "DISABLED", "reason": "models.enabled=false"}
        backend = self.config.get("backend", "openai_compatible")
        base_url = str(self.config.get("base_url") or "").rstrip("/")
        try:
            if backend == "workbench_remote":
                response = httpx.get(f"{base_url}/health", headers=self._headers(), timeout=float(self.config.get("request_timeout_seconds", 30)))
                response.raise_for_status()
                health = response.json()
                if health.get("status") != "ok":
                    raise ModelError("REMOTE_INFERENCE_UNHEALTHY", "远程控制面 health 状态异常")
                status_response = httpx.get(f"{base_url}/status", headers=self._headers(), timeout=float(self.config.get("request_timeout_seconds", 30)))
                status_response.raise_for_status()
                runtime = status_response.json()
                return {
                    "status": "AVAILABLE",
                    "backend": backend,
                    "base_url": base_url,
                    "control_plane": "ONLINE",
                    "active_model": runtime.get("active_model"),
                    "model_status": runtime.get("model_status"),
                    "model_healthy": runtime.get("model_healthy"),
                    "available_models": runtime.get("available_models", []),
                    "gpu_id": runtime.get("gpu_id"),
                }
            else:
                response = httpx.get(f"{base_url}/models", headers=self._headers(), timeout=float(self.config.get("request_timeout_seconds", 30)))
            response.raise_for_status()
            return {"status": "AVAILABLE", "backend": backend, "base_url": base_url}
        except Exception as exc:
            return {"status": "UNAVAILABLE", "backend": backend, "base_url": base_url, "error": f"{type(exc).__name__}: {exc}"}

    def generate(self, *, purpose: str, system_prompt: str, payload: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise ModelError("MODEL_DISABLED", "模型调用已在配置中关闭")
        self.calls += 1
        call_dir = self.trace_root / f"model_{self.calls:03d}_{purpose.lower()}"
        request = {
            "purpose": purpose,
            "model": self.config.get("model_name"),
            "system_prompt": system_prompt,
            "payload": payload,
            "schema": schema,
            "temperature": float(self.config.get("temperature", 0.1)),
            "output_policy": str(self.config.get("output_policy", {}).get("strategy") or "STAGE_AWARE"),
            "stage_max_output_tokens": self._stage_max_output_tokens(purpose),
        }
        write_json(call_dir / "request.json", request)
        started = time.monotonic()
        try:
            if self.config.get("backend") == "workbench_remote":
                response = self._workbench_remote(request)
            else:
                response = self._openai_compatible(request)
            try:
                Draft202012Validator(schema).validate(response)
            except ValidationError as exc:
                raise ModelError("MODEL_STRUCTURED_OUTPUT_SCHEMA_MISMATCH", f"{purpose} 响应不满足 JSON Schema: {exc.message}") from exc
            write_json(call_dir / "response.json", response)
            write_json(call_dir / "status.json", {"status": "COMPLETED", "elapsed_seconds": round(time.monotonic() - started, 3)})
            return response
        except Exception as exc:
            write_json(call_dir / "status.json", {"status": "FAILED", "elapsed_seconds": round(time.monotonic() - started, 3), "error": f"{type(exc).__name__}: {exc}"})
            if isinstance(exc, ModelError):
                raise
            raise ModelError("MODEL_CALL_FAILED", f"{purpose} 模型调用失败: {exc}") from exc

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.config.get("api_key"):
            headers["Authorization"] = f"Bearer {self.config['api_key']}"
        return headers

    def _stage_max_output_tokens(self, purpose: str) -> int | None:
        policy = self.config.get("output_policy", {})
        if policy.get("strategy") != "STAGE_AWARE":
            return None
        value = (policy.get("stage_max_output_tokens") or {}).get(str(purpose).upper())
        return int(value) if value is not None else None

    def _openai_compatible(self, request: dict[str, Any]) -> dict[str, Any]:
        raise ModelError(
            "DYNAMIC_TOKEN_BUDGET_REQUIRES_WORKBENCH_REMOTE",
            "动态 token 预算必须由持有实际 checkpoint tokenizer 的 Workbench 远端计算",
        )

    def _workbench_remote(self, request: dict[str, Any]) -> dict[str, Any]:
        base_url = str(self.config.get("base_url") or "").rstrip("/")
        self._validate_remote_url(base_url)
        purpose = str(request["purpose"]).strip().upper()
        routes = self.config.get("remote", {}).get("purpose_routes", {})
        endpoint = next(
            (
                str(route)
                for route, purposes in routes.items()
                if purpose in {str(value).strip().upper() for value in purposes}
            ),
            None,
        )
        if endpoint not in {"planner", "knowledge", "fusion"}:
            raise ModelError("MODEL_PURPOSE_ROUTE_MISSING", f"未配置 purpose 路由: {purpose}")
        request_id = f"REQ_{secrets.token_hex(16)}"
        body = {
            "request_id": request_id,
            "purpose": request["purpose"],
            "messages": [
                {"role": "system", "content": request["system_prompt"]},
                {"role": "user", "content": json.dumps(jsonable(request["payload"]), ensure_ascii=False)},
            ],
            "schema": request["schema"],
            "temperature": request["temperature"],
            "output_policy": request["output_policy"],
            "stage_max_output_tokens": request.get("stage_max_output_tokens"),
        }
        timeout = float(self.config.get("request_timeout_seconds", 120))
        job_id = self._submit(base_url, endpoint, body, timeout)
        result = self._wait_job(base_url, job_id, timeout)
        value = result.get("data", result.get("response", result))
        if not isinstance(value, dict):
            raise ModelError("MODEL_RESULT_INVALID", "远端结构化结果不是 JSON 对象")
        return value

    def run_hulu_batch(self, *, case_id: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        """按 Workbench 契约延迟上传 Planner 选中的图像，再执行一个病例批次。"""
        if not self.enabled or self.config.get("backend") != "workbench_remote":
            raise ModelError("HULU_BACKEND_NOT_CONFIGURED", "Hulu 需要启用 workbench_remote")
        base_url = str(self.config.get("base_url") or "").rstrip("/")
        self._validate_remote_url(base_url)
        remote_tasks: list[dict[str, Any]] = []
        receipts: list[dict[str, Any]] = []
        for task in tasks:
            remote_inputs = []
            for value in task.get("inputs") or []:
                image_path = Path(str(value["image_path"]))
                receipt = self._ensure_remote_file(base_url, image_path)
                receipts.append({"artifact_ref": value["artifact_ref"], **receipt})
                remote_inputs.append({
                    key: item for key, item in value.items() if key != "image_path"
                } | {"file_id": receipt["file_id"]})
            if not remote_inputs:
                raise ModelError("HULU_INPUT_REQUIRED", "Hulu 任务至少需要一个已选择图像")
            remote_tasks.append({
                "task_id": task["task_id"],
                "artifact_ref": task["artifact_ref"],
                "modality": task["modality"],
                "inputs": remote_inputs,
                "prompt": task["prompt"],
                "output_schema": task["output_schema"],
                "max_output_tokens": int(
                    (self.config.get("output_policy", {}).get("stage_max_output_tokens") or {}).get("HULU_OBSERVATION", 4096)
                ),
            })
        request_id = f"REQ_{secrets.token_hex(16)}"
        body = {"request_id": request_id, "case_id": case_id, "tasks": remote_tasks}
        timeout = float(self.config.get("request_timeout_seconds", 120))
        job_id = self._submit(base_url, "imaging/batch", body, timeout)
        result = self._wait_job(base_url, job_id, timeout, return_result_on_failure=True)
        rows = result.get("results")
        if not isinstance(rows, list) or not rows:
            raise ModelError("HULU_BATCH_RESULT_INVALID", "Hulu batch 没有返回任务结果")
        completed = [item for item in rows if str(item.get("status") or "").lower() == "completed"]
        if not completed:
            raise ModelError("HULU_BATCH_FAILED", json.dumps(result, ensure_ascii=False))
        return {"status": "PASS" if len(completed) == len(rows) else "REVIEW_REQUIRED", "job_id": job_id, "receipts": receipts, **result}

    def run_quantitative_case(
        self,
        *,
        case_id: str,
        visit_id: str | None,
        modality_paths: dict[str, Path],
        output_dir: Path,
        operation: str = "FULL_CASE",
        reference_profile: str | None = None,
        requested_regions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run one FastSurfer/ANTs case through the existing remote job control plane."""

        if not self.enabled or self.config.get("backend") != "workbench_remote":
            raise ModelError("REMOTE_QUANTITATIVE_BACKEND_NOT_CONFIGURED", "远端定量需要启用 workbench_remote")
        if "MRI" not in modality_paths:
            raise ModelError("REMOTE_QUANTITATIVE_MRI_REQUIRED", "FastSurfer 定量必须提供 MRI")
        base_url = str(self.config.get("base_url") or "").rstrip("/")
        self._validate_remote_url(base_url)
        receipts: list[dict[str, Any]] = []
        inputs: list[dict[str, str]] = []
        for modality in ("MRI", "ABETA_PET", "FDG_PET"):
            path = modality_paths.get(modality)
            if path is None:
                continue
            receipt = self._ensure_remote_file(base_url, Path(path))
            receipts.append({"modality": modality, **receipt})
            inputs.append({"modality": modality, "file_id": str(receipt["file_id"])})
        request_id = f"REQ_{secrets.token_hex(16)}"
        body = {
            "request_id": request_id,
            "case_id": case_id,
            "visit_id": visit_id,
            "inputs": inputs,
            "operation": operation,
            "reference_profile": reference_profile,
            "requested_regions": list(requested_regions or []),
        }
        timeout = float(self.config.get("request_timeout_seconds", 120))
        job_id = self._submit(base_url, "quantitative", body, timeout)
        quantitative_config = self.tool_config.get("remote_quantitative", {})
        result = self._wait_job(
            base_url,
            job_id,
            timeout,
            job_timeout_seconds=float(
                quantitative_config.get("job_timeout_seconds", self.config.get("job_timeout_seconds", 1800))
            ),
        )
        artifacts = self._download_quantitative_artifacts(
            base_url=base_url,
            job_id=job_id,
            artifacts=result.get("artifacts") or [],
            output_dir=output_dir,
            timeout=timeout,
            max_download_bytes=int(quantitative_config.get("max_download_bytes", 4 * 1024 * 1024 * 1024)),
        )
        return {**result, "job_id": job_id, "receipts": receipts, "artifacts": artifacts}

    def _submit(self, base_url: str, endpoint: str, body: dict[str, Any], timeout: float) -> str:
        try:
            submitted = httpx.post(f"{base_url}/{endpoint}", headers=self._headers(), json=body, timeout=timeout)
            submitted.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ModelError("REMOTE_HTTP_TIMEOUT", f"提交 {endpoint} 超时") from exc
        except httpx.RequestError as exc:
            raise ModelError("REMOTE_INFERENCE_UNAVAILABLE", f"远程推理节点不可用: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise ModelError("REMOTE_REQUEST_REJECTED", f"{endpoint} 返回 HTTP {exc.response.status_code}: {exc.response.text[:1000]}") from exc
        job_id = str(submitted.json().get("job_id") or "")
        if not job_id:
            raise ModelError("REMOTE_JOB_ID_MISSING", f"{endpoint} 响应缺少 job_id")
        if body.get("request_id") and job_id != body["request_id"]:
            raise ModelError("REMOTE_JOB_ID_MISMATCH", "远程 job_id 与幂等 request_id 不一致")
        self._write_job_journal(job_id, endpoint, "QUEUED")
        return job_id

    def _wait_job(
        self,
        base_url: str,
        job_id: str,
        timeout: float,
        *,
        job_timeout_seconds: float | None = None,
        return_result_on_failure: bool = False,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + float(
            job_timeout_seconds if job_timeout_seconds is not None else self.config.get("job_timeout_seconds", 1800)
        )
        while time.monotonic() < deadline:
            try:
                response = httpx.get(f"{base_url}/jobs/{job_id}", headers=self._headers(), timeout=timeout)
                response.raise_for_status()
            except httpx.TimeoutException as exc:
                self._write_job_journal(job_id, "REMOTE_JOB", "DISCONNECTED", {"code": "REMOTE_HTTP_TIMEOUT"})
                raise ModelError("REMOTE_HTTP_TIMEOUT", f"查询远程作业 {job_id} 超时，可按 job_id 恢复") from exc
            except httpx.RequestError as exc:
                self._write_job_journal(job_id, "REMOTE_JOB", "DISCONNECTED", {"code": "REMOTE_INFERENCE_DISCONNECTED"})
                raise ModelError("REMOTE_INFERENCE_DISCONNECTED", f"远程连接中断；保留 job_id={job_id} 可恢复: {exc}") from exc
            job = response.json()
            self._write_job_journal(job_id, str(job.get("kind") or "REMOTE_JOB"), str(job.get("status") or "UNKNOWN"), job.get("error"))
            if job.get("status") == "COMPLETED":
                result = job.get("result") or {}
                if not isinstance(result, dict):
                    raise ModelError("REMOTE_JOB_RESULT_INVALID", "远端作业结果不是 JSON 对象")
                return result
            if job.get("status") == "FAILED":
                result = job.get("result")
                if return_result_on_failure and isinstance(result, dict):
                    return result
                raise ModelError("REMOTE_MODEL_JOB_FAILED", json.dumps(job.get("error"), ensure_ascii=False))
            time.sleep(float(self.config.get("poll_interval_seconds", 0.5)))
        raise ModelError("REMOTE_MODEL_TIMEOUT", f"远端作业 {job_id} 超时")

    def _download_quantitative_artifacts(
        self,
        *,
        base_url: str,
        job_id: str,
        artifacts: Any,
        output_dir: Path,
        timeout: float,
        max_download_bytes: int,
    ) -> list[dict[str, Any]]:
        if not isinstance(artifacts, list):
            raise ModelError("REMOTE_ARTIFACT_MANIFEST_INVALID", "远端定量产物清单不是数组")
        destination = output_dir / "tool_artifacts" / "remote_quantitative" / job_id
        destination.mkdir(parents=True, exist_ok=True)
        downloaded: list[dict[str, Any]] = []
        total = 0
        for item in artifacts:
            if not isinstance(item, dict):
                raise ModelError("REMOTE_ARTIFACT_MANIFEST_INVALID", "远端定量产物条目不是对象")
            artifact_id = str(item.get("artifact_id") or "")
            if not REMOTE_ARTIFACT_ID.fullmatch(artifact_id):
                raise ModelError("REMOTE_ARTIFACT_ID_INVALID", "远端定量产物缺少安全 artifact_id")
            raw_filename = str(item.get("filename") or artifact_id)
            filename = Path(raw_filename).name
            if raw_filename != filename or filename in {"", ".", ".."}:
                raise ModelError("REMOTE_ARTIFACT_FILENAME_INVALID", "远端定量产物文件名不安全")
            try:
                claimed_size = int(item["size_bytes"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelError("REMOTE_ARTIFACT_SIZE_INVALID", "远端定量产物大小无效") from exc
            if claimed_size < 0 or total + claimed_size > max_download_bytes:
                raise ModelError("REMOTE_ARTIFACT_DOWNLOAD_LIMIT", "远端定量产物超过下载上限")
            target = destination / filename
            if target.exists():
                raise ModelError("REMOTE_ARTIFACT_FILENAME_DUPLICATED", f"远端定量产物文件名重复: {filename}")
            temporary = destination / f".{artifact_id}.download"
            received = 0
            try:
                with httpx.stream(
                    "GET",
                    f"{base_url}/artifacts/{job_id}/{artifact_id}",
                    headers=self._headers(),
                    timeout=timeout,
                ) as response:
                    response.raise_for_status()
                    with temporary.open("xb") as stream:
                        for chunk in response.iter_bytes():
                            received += len(chunk)
                            if total + received > max_download_bytes:
                                raise ModelError("REMOTE_ARTIFACT_DOWNLOAD_LIMIT", "远端定量产物超过下载上限")
                            stream.write(chunk)
                if received != claimed_size:
                    raise ModelError("REMOTE_ARTIFACT_SIZE_MISMATCH", f"产物 {artifact_id} 下载大小不一致")
                temporary.replace(target)
            except httpx.TimeoutException as exc:
                raise ModelError("REMOTE_ARTIFACT_DOWNLOAD_TIMEOUT", f"下载产物 {artifact_id} 超时") from exc
            except httpx.RequestError as exc:
                raise ModelError("REMOTE_ARTIFACT_DOWNLOAD_DISCONNECTED", f"下载产物 {artifact_id} 时连接中断") from exc
            except httpx.HTTPStatusError as exc:
                raise ModelError("REMOTE_ARTIFACT_DOWNLOAD_REJECTED", f"下载产物 {artifact_id} 返回 HTTP {exc.response.status_code}") from exc
            finally:
                temporary.unlink(missing_ok=True)
            total += received
            downloaded.append({**item, "path": str(target.resolve())})
        return downloaded

    def _write_job_journal(self, job_id: str, kind: str, status: str, error: Any = None) -> None:
        root_value = self.config.get("remote", {}).get("journal_root", "data/runtime/remote_jobs")
        root = Path(str(root_value))
        if not root.is_absolute():
            root = self.project_root / root
        write_json(root / f"{job_id}.json", {"job_id": job_id, "kind": kind, "status": status, "error": error})

    def _ensure_remote_file(self, base_url: str, path: Path) -> dict[str, Any]:
        suffixes = (".nii", ".nii.gz", ".png", ".jpg", ".jpeg")
        if not path.is_file() or not path.name.lower().endswith(suffixes):
            raise ModelError("REMOTE_FILE_INVALID", f"远端服务只接受现有 NIfTI/PNG/JPG: {path}")
        key = str(path.resolve())
        if key in self._uploaded_files:
            return {**self._uploaded_files[key], "already_uploaded_this_run": True}
        chunk_size = int(self.config.get("remote", {}).get("upload_chunk_size_bytes", 4 * 1024 * 1024))
        timeout = float(self.config.get("request_timeout_seconds", 120))
        headers = self._headers()
        headers.update({"Content-Type": "application/octet-stream", "X-Filename": path.name})
        try:
            with path.open("rb") as stream:
                uploaded = httpx.post(f"{base_url}/files/upload", headers=headers, content=_file_chunks(stream, chunk_size), timeout=timeout)
            uploaded.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ModelError("REMOTE_UPLOAD_TIMEOUT", f"上传影像超时: {path.name}") from exc
        except httpx.RequestError as exc:
            raise ModelError("REMOTE_UPLOAD_DISCONNECTED", f"上传 NIfTI 时连接中断: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise ModelError("REMOTE_UPLOAD_REJECTED", f"上传返回 HTTP {exc.response.status_code}: {exc.response.text[:1000]}") from exc
        receipt = uploaded.json()
        if not str(receipt.get("file_id") or "").startswith("file_"):
            raise ModelError("REMOTE_UPLOAD_RECEIPT_INVALID", "服务器上传回执缺少普通 file_id")
        value = {"file_id": str(receipt["file_id"]), "format": receipt.get("format"), "size_bytes": receipt.get("size_bytes")}
        self._uploaded_files[key] = value
        return value

    def _validate_remote_url(self, base_url: str) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ModelError("REMOTE_INFERENCE_URL_INVALID", f"无效远程地址: {base_url}")
        allow = bool(self.config.get("remote", {}).get("allow_non_loopback", False))
        if not allow and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ModelError("REMOTE_INFERENCE_URL_MUST_USE_SSH_TUNNEL", "默认只允许通过本机 SSH 隧道访问推理服务")


def _parse_json_object(value: str) -> dict[str, Any]:
    text = value.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].lstrip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ModelError("MODEL_JSON_INVALID", "模型响应中没有 JSON 对象")
        parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ModelError("MODEL_JSON_NOT_OBJECT", "模型响应必须是 JSON 对象")
    return parsed


def _file_chunks(stream: Any, chunk_size: int) -> Iterator[bytes]:
    while chunk := stream.read(chunk_size):
        yield chunk
