"""Process-level lifecycle manager for mutually exclusive single-GPU models."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, IO, TypeVar

from remote_runtime.model_config import ModelDeploymentConfig, ModelSchedulingConfig


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def _append_vllm_model_args(
    argv: list[str],
    *,
    dtype: str,
    quantization: str | None,
) -> None:
    if dtype.strip():
        argv.extend(["--dtype", dtype.strip()])
    if quantization and quantization.strip():
        argv.extend(["--quantization", quantization.strip()])


class ModelStatus(str, Enum):
    NONE = "NONE"
    STARTING_BAICHUAN = "STARTING_BAICHUAN"
    BAICHUAN_READY = "BAICHUAN_READY"
    STOPPING_BAICHUAN = "STOPPING_BAICHUAN"
    STARTING_HULU = "STARTING_HULU"
    HULU_READY = "HULU_READY"
    STOPPING_HULU = "STOPPING_HULU"
    STARTING_MEDGEMMA = "STARTING_MEDGEMMA"
    MEDGEMMA_READY = "MEDGEMMA_READY"
    STOPPING_MEDGEMMA = "STOPPING_MEDGEMMA"
    ERROR = "ERROR"


class ActiveModel(str, Enum):
    BAICHUAN = "BAICHUAN"
    HULU = "HULU"
    MEDGEMMA = "MEDGEMMA"


class ModelManagerError(RuntimeError):
    pass


class _InterProcessLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._stream: IO[bytes] | None = None

    def try_acquire(self) -> bool:
        """Attempt to acquire the one-byte lock without blocking the caller."""

        if self._stream is not None:
            raise RuntimeError("INTERPROCESS_LOCK_ALREADY_HELD")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        stream = self._path.open("a+b")
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                stream.close()
                return False
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                stream.close()
                return False
        self._stream = stream
        return True

    def release(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


class ModelManager:
    """CPU-resident controller; it never imports torch, transformers, or vLLM."""

    def __init__(self, config: ModelSchedulingConfig) -> None:
        self.config = config
        self._switch_lock = asyncio.Lock()
        self._execution_lock = asyncio.Lock()
        self._process_lock = _InterProcessLock(Path(config.scheduler_lock_path))
        self._active_model: ActiveModel | None = None
        self._active_process: subprocess.Popen[bytes] | None = None
        self._active_log: IO[bytes] | None = None
        self._status = ModelStatus.NONE

    def get_active_model(self) -> ActiveModel | None:
        return self._active_model

    @property
    def model_status(self) -> ModelStatus:
        return self._status

    @property
    def active_process(self) -> subprocess.Popen[bytes] | None:
        return self._active_process

    @asynccontextmanager
    async def execution_lease(self, *, case_id: str) -> AsyncIterator[None]:
        """Serialize the whole case so another request cannot switch its model away."""

        async with self._execution_lock:
            # A blocking lock inside to_thread can acquire after its waiter is
            # cancelled, leaving the process-wide GPU lease orphaned. Polling a
            # non-blocking OS lock keeps cancellation points explicit.
            while not self._process_lock.try_acquire():
                await asyncio.sleep(0.1)
            LOGGER.info("model_execution_lease_acquired case_id=%s gpu_id=%s", case_id, self.config.gpu_id)
            try:
                yield
            finally:
                self._process_lock.release()
                LOGGER.info("model_execution_lease_released case_id=%s gpu_id=%s", case_id, self.config.gpu_id)

    async def switch_to_baichuan(self) -> None:
        async with self._switch_lock:
            if self._active_model == ActiveModel.BAICHUAN:
                if await self.health_check():
                    return
                await self._stop_baichuan_locked()
            elif self._active_model == ActiveModel.HULU:
                await self._stop_hulu_locked()
            elif self._active_model == ActiveModel.MEDGEMMA:
                await self._stop_medgemma_locked()
            await self._start_baichuan_locked()

    async def switch_to_hulu(self, *, input_path: Path, output_path: Path, ready_path: Path) -> None:
        async with self._switch_lock:
            if self._active_model == ActiveModel.BAICHUAN:
                await self._stop_baichuan_locked()
            elif self._active_model == ActiveModel.HULU:
                raise ModelManagerError("HULU_BATCH_ALREADY_ACTIVE")
            elif self._active_model == ActiveModel.MEDGEMMA:
                await self._stop_medgemma_locked()
            await self._start_hulu_locked(input_path=input_path, output_path=output_path, ready_path=ready_path)

    async def switch_to_knowledge(self) -> None:
        """Activate the Medical Knowledge Interpreter by logical role."""

        async with self._switch_lock:
            if self._active_model == ActiveModel.MEDGEMMA:
                if await self.health_check():
                    return
                await self._stop_medgemma_locked()
            elif self._active_model == ActiveModel.BAICHUAN:
                await self._stop_baichuan_locked()
            elif self._active_model == ActiveModel.HULU:
                await self._stop_hulu_locked()
            await self._start_medgemma_locked()

    async def call(
        self,
        role: str,
        operation: Callable[[ModelDeploymentConfig], Awaitable[T]],
    ) -> T:
        """Run an API-model operation after resolving and activating its logical role."""

        deployment = self.config.deployment_for_role(role)
        if deployment.backend != "vllm_openai":
            raise ModelManagerError(f"MODEL_ROLE_REQUIRES_BATCH_WORKER:{role}")
        if role.strip().lower() == "knowledge":
            await self.switch_to_knowledge()
        else:
            await self.switch_to_baichuan()
        return await operation(deployment)

    async def start_baichuan(self) -> None:
        async with self._switch_lock:
            await self._start_baichuan_locked()

    async def stop_baichuan(self) -> None:
        async with self._switch_lock:
            await self._stop_baichuan_locked()

    async def load_hulu(self, *, input_path: Path, output_path: Path, ready_path: Path) -> None:
        async with self._switch_lock:
            await self._start_hulu_locked(input_path=input_path, output_path=output_path, ready_path=ready_path)

    async def unload_hulu(self) -> None:
        async with self._switch_lock:
            await self._stop_hulu_locked()

    async def health_check(self) -> bool:
        if self._active_model == ActiveModel.BAICHUAN:
            process = self._active_process
            if process is None or process.poll() is not None:
                return False
            if await asyncio.to_thread(_process_tree_has_zombie, process.pid):
                LOGGER.error(
                    "baichuan_process_tree_unhealthy reason=zombie_descendant pid=%s",
                    process.pid,
                )
                return False
            return await asyncio.to_thread(_http_ok, self.config.baichuan_health_url, 2.0)
        if self._active_model == ActiveModel.HULU:
            process = self._active_process
            return bool(process is not None and process.poll() is None)
        if self._active_model == ActiveModel.MEDGEMMA:
            process = self._active_process
            if process is None or process.poll() is not None:
                return False
            if await asyncio.to_thread(_process_tree_has_zombie, process.pid):
                LOGGER.error(
                    "medgemma_process_tree_unhealthy reason=zombie_descendant pid=%s",
                    process.pid,
                )
                return False
            return await asyncio.to_thread(_http_ok, self.config.medgemma_health_url, 2.0)
        return False

    async def wait_gpu_free(self) -> None:
        deadline = time.monotonic() + self.config.gpu_free_timeout_seconds
        last_used: int | None = None
        while time.monotonic() < deadline:
            last_used = await asyncio.to_thread(self._gpu_memory_used_mb)
            if last_used <= self.config.gpu_free_threshold_mb:
                LOGGER.info("gpu_free_confirmed gpu_id=%s memory_used_mb=%s", self.config.gpu_id, last_used)
                return
            await asyncio.sleep(1.0)
        raise ModelManagerError(f"GPU_FREE_TIMEOUT:memory_used_mb={last_used}")

    async def restart_baichuan(self, *, reason: str) -> None:
        """Replace only the Baichuan process tree owned by this manager.

        Callers must hold ``execution_lease`` so another case cannot switch the
        single GPU while recovery is in progress. The manager never discovers
        or terminates processes by GPU PID, which keeps unrelated users' jobs
        outside the recovery boundary.
        """

        async with self._switch_lock:
            if self._active_model != ActiveModel.BAICHUAN:
                raise ModelManagerError("BAICHUAN_RECOVERY_WITHOUT_ACTIVE_MODEL")
            LOGGER.warning(
                "baichuan_recovery_started reason=%s pid=%s",
                reason,
                self._active_process.pid if self._active_process else None,
            )
            await self._stop_baichuan_locked()
            await self._start_baichuan_locked()
            LOGGER.info(
                "baichuan_recovery_completed reason=%s pid=%s",
                reason,
                self._active_process.pid if self._active_process else None,
            )

    async def restart_knowledge(self, *, reason: str) -> None:
        """Restart only the MedGemma process tree owned by this manager."""

        async with self._switch_lock:
            if self._active_model != ActiveModel.MEDGEMMA:
                raise ModelManagerError("MEDGEMMA_RECOVERY_WITHOUT_ACTIVE_MODEL")
            LOGGER.warning(
                "medgemma_recovery_started reason=%s pid=%s",
                reason,
                self._active_process.pid if self._active_process else None,
            )
            await self._stop_medgemma_locked()
            await self._start_medgemma_locked()
            LOGGER.info(
                "medgemma_recovery_completed reason=%s pid=%s",
                reason,
                self._active_process.pid if self._active_process else None,
            )

    async def recover_to_none(self) -> None:
        async with self._switch_lock:
            try:
                await self._terminate_active_process()
                await self.wait_gpu_free()
                self._status = ModelStatus.NONE
            except Exception:
                self._status = ModelStatus.ERROR
                raise

    async def shutdown(self) -> None:
        """Terminate only a process owned by this manager during API shutdown."""

        async with self._switch_lock:
            had_owned_process = self._active_process is not None
            await self._terminate_active_process()
            if had_owned_process:
                try:
                    await self.wait_gpu_free()
                except ModelManagerError:
                    LOGGER.exception("gpu_release_check_failed_during_shutdown gpu_id=%s", self.config.gpu_id)
            self._status = ModelStatus.NONE

    async def _start_baichuan_locked(self) -> None:
        if self._active_model == ActiveModel.BAICHUAN and await self.health_check():
            return
        if self._active_process is not None:
            raise ModelManagerError("ANOTHER_MODEL_PROCESS_IS_ACTIVE")
        self._status = ModelStatus.STARTING_BAICHUAN
        try:
            await self.wait_gpu_free()
            argv = [
                self.config.baichuan_vllm_bin,
                "serve",
                self.config.baichuan_model_path,
                "--served-model-name",
                self.config.baichuan_served_model_name,
                "--host",
                self.config.baichuan_host,
                "--port",
                str(self.config.baichuan_port),
                "--max-model-len",
                str(self.config.baichuan_max_model_len),
                "--gpu-memory-utilization",
                str(self.config.baichuan_gpu_memory_utilization),
            ]
            _append_vllm_model_args(
                argv,
                dtype=self.config.baichuan_dtype,
                quantization=self.config.baichuan_quantization,
            )
            if self.config.baichuan_trust_remote_code:
                argv.append("--trust-remote-code")
            if self.config.baichuan_generation_config:
                argv.extend(["--generation-config", self.config.baichuan_generation_config])
            if self.config.baichuan_disable_log_requests:
                argv.append("--disable-log-requests")
            self._spawn(
                argv,
                model=ActiveModel.BAICHUAN,
                log_name="baichuan-vllm.log",
                extra_env={"VLLM_USE_V1": "0" if self.config.baichuan_engine_mode == "v0" else "1"},
            )
            await self._wait_baichuan_ready()
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("baichuan_start")
            raise
        self._status = ModelStatus.BAICHUAN_READY
        LOGGER.info("model_ready active_model=BAICHUAN gpu_id=%s pid=%s", self.config.gpu_id, self._active_process.pid if self._active_process else None)

    async def _stop_baichuan_locked(self) -> None:
        if self._active_model != ActiveModel.BAICHUAN:
            return
        self._status = ModelStatus.STOPPING_BAICHUAN
        try:
            await self._terminate_active_process()
            await self._wait_port_closed()
            await self.wait_gpu_free()
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("baichuan_stop")
            raise
        self._status = ModelStatus.NONE

    async def _start_hulu_locked(self, *, input_path: Path, output_path: Path, ready_path: Path) -> None:
        if self._active_process is not None:
            raise ModelManagerError("ANOTHER_MODEL_PROCESS_IS_ACTIVE")
        self._status = ModelStatus.STARTING_HULU
        try:
            await self.wait_gpu_free()
            worker = Path(__file__).resolve().parent / "hulu_worker.py"
            argv = [
                self.config.hulu_python,
                str(worker),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--ready",
                str(ready_path),
            ]
            env = {
                "HULU_MODEL_PATH": self.config.hulu_model_path,
                "HULU_SERVED_MODEL_NAME": self.config.hulu_served_model_name,
                "HULU_DTYPE": self.config.hulu_dtype,
                "HULU_QUANTIZATION": self.config.hulu_quantization or "",
                "HULU_NII_NUM_SLICES": str(self.config.hulu_nii_num_slices),
                "HULU_NII_AXIS": str(self.config.hulu_nii_axis),
                "HULU_ATTENTION_IMPL": self.config.hulu_attention_impl,
                "HULU_TARGET_POSITION_WINDOW_TOKENS": str(self.config.hulu_target_position_window_tokens),
                "HULU_POSITION_WINDOW_TOKENS": str(self.config.hulu_position_window_tokens),
                "HULU_VALIDATION_STATUS": self.config.hulu_validation_status,
                "HULU_MAX_OUTPUT_TOKENS": str(self.config.hulu_max_output_tokens),
                "HULU_PREPROCESSOR_MAX_INPUT_TOKENS": str(self.config.hulu_preprocessor_max_input_tokens),
                "HULU_LEGACY_PREPROCESSOR_LIMIT_TOKENS": str(self.config.hulu_legacy_preprocessor_limit_tokens),
                "TOKEN_SAFETY_MARGIN_TOKENS": str(self.config.structured_safety_margin_tokens),
                "MINIMUM_OUTPUT_TOKENS": str(self.config.structured_minimum_output_tokens),
                "HULU_TASK_TIMEOUT_SECONDS": str(self.config.hulu_task_timeout_seconds),
                "HULU_OOM_RETRY_COUNT": str(self.config.hulu_oom_retry_count),
                "HULU_OOM_FALLBACK_SLICES": str(self.config.hulu_oom_fallback_slices),
            }
            self._spawn(argv, model=ActiveModel.HULU, log_name="hulu-worker.log", extra_env=env)
            await self._wait_ready_marker(ready_path)
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("hulu_start")
            raise
        self._status = ModelStatus.HULU_READY
        LOGGER.info("model_ready active_model=HULU gpu_id=%s pid=%s", self.config.gpu_id, self._active_process.pid if self._active_process else None)

    async def _stop_hulu_locked(self) -> None:
        if self._active_model != ActiveModel.HULU:
            return
        self._status = ModelStatus.STOPPING_HULU
        try:
            await self._terminate_active_process()
            await self.wait_gpu_free()
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("hulu_stop")
            raise
        self._status = ModelStatus.NONE

    async def _start_medgemma_locked(self) -> None:
        if self._active_model == ActiveModel.MEDGEMMA and await self.health_check():
            return
        if self._active_process is not None:
            raise ModelManagerError("ANOTHER_MODEL_PROCESS_IS_ACTIVE")
        self._status = ModelStatus.STARTING_MEDGEMMA
        try:
            await self.wait_gpu_free()
            argv = [
                self.config.medgemma_vllm_bin,
                "serve",
                self.config.medgemma_model_path,
                "--served-model-name",
                self.config.medgemma_served_model_name,
                "--host",
                self.config.medgemma_host,
                "--port",
                str(self.config.medgemma_port),
                "--max-model-len",
                str(self.config.medgemma_max_model_len),
                "--gpu-memory-utilization",
                str(self.config.medgemma_gpu_memory_utilization),
            ]
            _append_vllm_model_args(
                argv,
                dtype=self.config.medgemma_dtype,
                quantization=self.config.medgemma_quantization,
            )
            if self.config.medgemma_structured_output_backend != "auto":
                argv.extend(["--guided-decoding-backend", self.config.medgemma_structured_output_backend])
            self._spawn(argv, model=ActiveModel.MEDGEMMA, log_name="medgemma-vllm.log")
            await self._wait_model_ready(
                url=self.config.medgemma_health_url,
                start_error="MEDGEMMA_START_FAILED",
                timeout_error="MEDGEMMA_HEALTH_TIMEOUT",
            )
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("medgemma_start")
            raise
        self._status = ModelStatus.MEDGEMMA_READY
        LOGGER.info(
            "model_ready active_model=MEDGEMMA gpu_id=%s pid=%s",
            self.config.gpu_id,
            self._active_process.pid if self._active_process else None,
        )

    async def _stop_medgemma_locked(self) -> None:
        if self._active_model != ActiveModel.MEDGEMMA:
            return
        self._status = ModelStatus.STOPPING_MEDGEMMA
        try:
            await self._terminate_active_process()
            await self._wait_model_port_closed(
                url=self.config.medgemma_health_url,
                error_code="MEDGEMMA_PORT_STILL_OPEN",
            )
            await self.wait_gpu_free()
        except BaseException:
            self._status = ModelStatus.ERROR
            await self._cleanup_failed_transition("medgemma_stop")
            raise
        self._status = ModelStatus.NONE

    async def _cleanup_failed_transition(self, transition: str) -> None:
        """Best-effort cleanup without replacing the transition's root error."""

        try:
            await asyncio.shield(self._terminate_active_process())
        except BaseException:
            LOGGER.exception("model_transition_cleanup_failed transition=%s", transition)

    def _spawn(
        self,
        argv: list[str],
        *,
        model: ActiveModel,
        log_name: str,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        log_root = Path(self.config.model_log_root)
        log_root.mkdir(parents=True, exist_ok=True)
        log = (log_root / log_name).open("ab", buffering=0)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.config.gpu_id)
        _prepend_pythonpath(env, Path(__file__).resolve().parents[1])
        env.update(extra_env or {})
        try:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                shell=False,
                start_new_session=os.name != "nt",
            )
        except Exception:
            log.close()
            raise
        self._active_process = process
        self._active_log = log
        self._active_model = model
        LOGGER.info("model_process_started active_model=%s gpu_id=%s pid=%s", model.value, self.config.gpu_id, process.pid)

    async def _wait_baichuan_ready(self) -> None:
        await self._wait_model_ready(
            url=self.config.baichuan_health_url,
            start_error="BAICHUAN_START_FAILED",
            timeout_error="BAICHUAN_HEALTH_TIMEOUT",
        )

    async def _wait_model_ready(self, *, url: str, start_error: str, timeout_error: str) -> None:
        deadline = time.monotonic() + self.config.model_start_timeout_seconds
        while time.monotonic() < deadline:
            self._raise_if_process_exited(start_error)
            if await asyncio.to_thread(_http_ok, url, 2.0):
                return
            await asyncio.sleep(1.0)
        raise ModelManagerError(timeout_error)

    async def _wait_ready_marker(self, ready_path: Path) -> None:
        deadline = time.monotonic() + self.config.model_start_timeout_seconds
        while time.monotonic() < deadline:
            if ready_path.is_file():
                payload = json.loads(ready_path.read_text(encoding="utf-8"))
                if payload.get("status") == "ready":
                    return
                raise ModelManagerError("HULU_READY_MARKER_INVALID")
            self._raise_if_process_exited("HULU_START_FAILED")
            await asyncio.sleep(1.0)
        raise ModelManagerError("HULU_READY_TIMEOUT")

    async def _terminate_active_process(self) -> None:
        process = self._active_process
        if process is None:
            self._clear_active_process()
            return
        if process.poll() is None:
            await asyncio.to_thread(_terminate_process_tree, process)
            try:
                await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=self.config.model_stop_timeout_seconds)
            except asyncio.TimeoutError:
                await asyncio.to_thread(_kill_process_tree, process)
                await asyncio.to_thread(process.wait)
        LOGGER.info("model_process_stopped active_model=%s gpu_id=%s pid=%s", self._active_model.value if self._active_model else None, self.config.gpu_id, process.pid)
        self._clear_active_process()

    def _clear_active_process(self) -> None:
        if self._active_log is not None:
            self._active_log.close()
        self._active_log = None
        self._active_process = None
        self._active_model = None

    def _raise_if_process_exited(self, code: str) -> None:
        if self._active_process is None or self._active_process.poll() is not None:
            return_code = self._active_process.returncode if self._active_process else None
            raise ModelManagerError(f"{code}:return_code={return_code}")

    async def _wait_port_closed(self) -> None:
        await self._wait_model_port_closed(url=self.config.baichuan_health_url, error_code="BAICHUAN_PORT_STILL_OPEN")

    async def _wait_model_port_closed(self, *, url: str, error_code: str) -> None:
        deadline = time.monotonic() + self.config.model_stop_timeout_seconds
        while time.monotonic() < deadline:
            if not await asyncio.to_thread(_http_ok, url, 0.5):
                return
            await asyncio.sleep(0.5)
        raise ModelManagerError(error_code)

    def _gpu_memory_used_mb(self) -> int:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={self.config.gpu_id}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
        if completed.returncode != 0:
            raise ModelManagerError("NVIDIA_SMI_QUERY_FAILED")
        try:
            return int(completed.stdout.strip().splitlines()[0])
        except (ValueError, IndexError) as exc:
            raise ModelManagerError("NVIDIA_SMI_OUTPUT_INVALID") from exc


def _prepend_pythonpath(env: dict[str, str], root: Path) -> None:
    """Make one-shot workers importable regardless of the runtime launch shell."""

    root_text = str(root)
    paths = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    if root_text not in paths:
        paths.insert(0, root_text)
    env["PYTHONPATH"] = os.pathsep.join(paths)


async def run_thread_call_to_completion(function: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Delay cancellation until a non-cancellable blocking model call has ended."""

    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        except Exception:
            LOGGER.exception("thread_call_failed_after_cancellation function=%s", getattr(function, "__name__", type(function).__name__))
        raise

def _process_tree_has_zombie(root_pid: int) -> bool:
    """Return whether a Linux-owned process tree contains a zombie child.

    vLLM's HTTP process can continue serving ``/health`` after its engine child
    has died. A zombie descendant is direct evidence of that stale state. On
    platforms without procfs the check deliberately falls back to the HTTP and
    parent-process checks above.
    """

    proc_root = Path("/proc")
    if os.name == "nt" or not proc_root.is_dir():
        return False
    pending = [root_pid]
    visited: set[int] = set()
    while pending:
        pid = pending.pop()
        if pid in visited:
            continue
        visited.add(pid)
        children_path = proc_root / str(pid) / "task" / str(pid) / "children"
        try:
            child_pids = [int(value) for value in children_path.read_text(encoding="ascii").split()]
        except (FileNotFoundError, PermissionError, OSError, ValueError):
            continue
        for child_pid in child_pids:
            try:
                stat = (proc_root / str(child_pid) / "stat").read_text(encoding="ascii")
                closing_parenthesis = stat.rfind(")")
                state = stat[closing_parenthesis + 2 :].split(maxsplit=1)[0]
            except (FileNotFoundError, PermissionError, OSError, IndexError):
                continue
            if state == "Z":
                return True
            pending.append(child_pid)
    return False



def _http_ok(url: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except (OSError, urllib.error.URLError):
        return False


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        process.terminate()
    else:
        os.killpg(process.pid, signal.SIGTERM)


def _kill_process_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        process.kill()
    else:
        os.killpg(process.pid, signal.SIGKILL)
