"""One-shot Hulu-Med batch worker executed by the isolated hulumed Python."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from remote_runtime.nifti_preprocessing import prepare_image_for_hulu


class HuluTokenBudgetError(ValueError):
    def __init__(self, code: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(code)
        self.code = code
        self.diagnostics = diagnostics


class HuluOutputError(ValueError):
    """Decoded model output that could not satisfy the visual contract."""

    def __init__(
        self,
        code: str,
        *,
        raw: str,
        raw_with_think: str,
        token_budget: dict[str, Any],
    ) -> None:
        super().__init__(code)
        self.raw = raw
        self.raw_with_think = raw_with_think
        self.token_budget = token_budget


def main() -> int:
    args = _arguments()
    input_path = Path(args.input)
    output_path = Path(args.output)
    ready_path = Path(args.ready)
    batch = json.loads(input_path.read_text(encoding="utf-8"))
    tasks = batch.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("HULU_BATCH_TASKS_INVALID")

    model_path = _required_env("HULU_MODEL_PATH")
    attention_impl = os.environ.get("HULU_ATTENTION_IMPL", "sdpa")
    dtype_name = os.environ.get("HULU_DTYPE", "bfloat16").strip().lower()
    quantization = os.environ.get("HULU_QUANTIZATION", "").strip() or None
    served_model_name = os.environ.get("HULU_SERVED_MODEL_NAME", "hulu-med-14b")
    default_slices = int(os.environ.get("HULU_NII_NUM_SLICES", "64"))
    multi_input_slices = int(os.environ.get("HULU_MULTI_INPUT_SLICES", "32"))
    fallback_slices = int(os.environ.get("HULU_OOM_FALLBACK_SLICES", "16"))
    retry_count = int(os.environ.get("HULU_OOM_RETRY_COUNT", "1"))
    nii_axis = int(os.environ.get("HULU_NII_AXIS", "2"))
    target_position_window_tokens = int(os.environ.get("HULU_TARGET_POSITION_WINDOW_TOKENS", "40960"))
    position_window_tokens = int(os.environ.get("HULU_POSITION_WINDOW_TOKENS", "40960"))
    validation_status = os.environ.get(
        "HULU_VALIDATION_STATUS",
        "PROCESSOR_AND_SHORT_GENERATION_VERIFIED_FULL_WINDOW_NOT_STRESS_TESTED",
    )
    max_output_tokens = int(os.environ.get("HULU_MAX_OUTPUT_TOKENS", "8192"))
    preprocessor_max_input_tokens = int(os.environ.get("HULU_PREPROCESSOR_MAX_INPUT_TOKENS", "40960"))
    legacy_preprocessor_limit_tokens = int(os.environ.get("HULU_LEGACY_PREPROCESSOR_LIMIT_TOKENS", "16384"))
    safety_margin_tokens = int(os.environ.get("TOKEN_SAFETY_MARGIN_TOKENS", "512"))
    minimum_output_tokens = int(os.environ.get("MINIMUM_OUTPUT_TOKENS", "1"))
    task_timeout = int(os.environ.get("HULU_TASK_TIMEOUT_SECONDS", "600"))

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    torch_dtype = _resolve_torch_dtype(torch, dtype_name)
    if quantization is not None:
        raise ValueError(f"HULU_QUANTIZATION_UNSUPPORTED:{quantization}")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor_limit_audit = _configure_processor_token_limit(
        processor,
        target_limit=preprocessor_max_input_tokens,
        legacy_limit=legacy_preprocessor_limit_tokens,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation=attention_impl,
    )
    model.eval()
    _atomic_json(ready_path, {
        "status": "ready",
        "task_count": len(tasks),
        "token_policy": {
            "strategy": "MAX_REMAINING",
            "target_position_window_tokens": target_position_window_tokens,
            "verified_effective_position_window_tokens": position_window_tokens,
            "position_window_tokens": position_window_tokens,
            "model_output_limit_tokens": max_output_tokens,
            "preprocessor_max_input_tokens": preprocessor_max_input_tokens,
            "legacy_preprocessor_limit_tokens": legacy_preprocessor_limit_tokens,
            "safety_margin_tokens": safety_margin_tokens,
            "minimum_output_tokens": minimum_output_tokens,
            "processor_limit_audit": processor_limit_audit,
            "validation_status": validation_status,
        },
        "validation_note": "Ready means model loaded; it is not a full-window hardware benchmark.",
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", buffering=1) as output:
        for task in tasks:
            result = _execute_task(
                task=task,
                model=model,
                processor=processor,
                torch=torch,
                default_slices=default_slices,
                multi_input_slices=multi_input_slices,
                fallback_slices=fallback_slices,
                retry_count=retry_count,
                nii_axis=nii_axis,
                position_window_tokens=position_window_tokens,
                max_output_tokens=min(max_output_tokens, int(task.get("max_output_tokens") or max_output_tokens)),
                preprocessor_max_input_tokens=preprocessor_max_input_tokens,
                safety_margin_tokens=safety_margin_tokens,
                minimum_output_tokens=minimum_output_tokens,
                task_timeout=task_timeout,
                derived_work_root=output_path.parent,
                model_provenance={
                    "model_name": served_model_name,
                    "backend": "local_transformers",
                    "dtype": dtype_name,
                    "quantization": quantization,
                },
            )
            output.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            output.flush()
            os.fsync(output.fileno())
    return 0


def _execute_task(
    *,
    task: dict[str, Any],
    model: Any,
    processor: Any,
    torch: Any,
    default_slices: int,
    multi_input_slices: int,
    fallback_slices: int,
    retry_count: int,
    nii_axis: int,
    position_window_tokens: int,
    max_output_tokens: int,
    preprocessor_max_input_tokens: int,
    safety_margin_tokens: int,
    minimum_output_tokens: int,
    task_timeout: int,
    derived_work_root: Path,
    model_provenance: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    task_id = str(task.get("task_id") or "UNKNOWN")
    modality = str(task.get("modality") or "UNKNOWN")
    artifact_ref = str(task.get("artifact_ref") or "UNKNOWN")
    task_inputs = list(task.get("inputs") or ()) or [
        {
            "artifact_ref": artifact_ref,
            "role": "primary_observation",
            "source_kind": "RAW",
            "modality": modality,
            "image_path": str(task["image_path"]),
        }
    ]
    slices = default_slices if len(task_inputs) == 1 else min(default_slices, multi_input_slices)
    attempts = 0
    last_error = "HULU_TASK_FAILED"
    raw: str | None = None
    raw_with_think: str | None = None
    input_preprocessing: dict[str, Any] | None = None
    token_budget: dict[str, Any] | None = None
    for attempt in range(retry_count + 1):
        attempts = attempt + 1
        try:
            with ExitStack() as stack:
                prepared_inputs = [
                    (
                        value,
                        stack.enter_context(
                            prepare_image_for_hulu(
                                str(value["image_path"]),
                                modality=str(value.get("modality") or modality),
                                work_root=derived_work_root,
                            )
                        ),
                    )
                    for value in task_inputs
                ]
                combination_mode = "JOINT_MULTI_IMAGE" if len(prepared_inputs) > 1 else "SINGLE_IMAGE"
                input_preprocessing = {
                    "combination_mode": combination_mode,
                    "inputs": [
                        {
                            "artifact_ref": value.get("artifact_ref"),
                            "role": value.get("role"),
                            "source_kind": value.get("source_kind"),
                            "modality": value.get("modality"),
                            "space": value.get("space"),
                            "region": value.get("region"),
                            "qc_status": value.get("qc_status"),
                            "display": value.get("display") or {},
                            "preprocessing": _slice_audit(prepared.metadata, slices=slices, axis=nii_axis),
                        }
                        for value, prepared in prepared_inputs
                    ],
                }
                image_paths = [prepared.image_path for _, prepared in prepared_inputs]
                input_refs = [str(value.get("artifact_ref") or "") for value, _ in prepared_inputs]
                target_regions = sorted({
                    region.strip()
                    for value, _ in prepared_inputs
                    for region in str(value.get("region") or "").split(",")
                    if region.strip()
                })
                model_prompt = _visual_context_prompt(str(task["prompt"]), task_inputs)
                try:
                    raw_with_think, raw, parsed, token_budget = _generate_hulu_output(
                        processor=processor,
                        model=model,
                        torch=torch,
                        image_paths=image_paths,
                        prompt=model_prompt,
                        nii_num_slices=slices,
                        nii_axis=nii_axis,
                        position_window_tokens=position_window_tokens,
                        max_output_tokens=max_output_tokens,
                        preprocessor_max_input_tokens=preprocessor_max_input_tokens,
                        safety_margin_tokens=safety_margin_tokens,
                        minimum_output_tokens=minimum_output_tokens,
                        task_timeout=task_timeout,
                        modality=modality,
                        input_refs=input_refs,
                        target_regions=target_regions,
                        output_schema=task.get("output_schema"),
                    )
                except ValueError as exc:
                    if (
                        len(prepared_inputs) <= 1
                        or not str(exc).startswith("HULU_MULTI_IMAGE_CONTRACT_UNSUPPORTED")
                    ):
                        raise
                    raw_with_think, raw, parsed, token_budget = _separate_observation_text_fusion(
                        processor=processor,
                        model=model,
                        torch=torch,
                        prepared_inputs=prepared_inputs,
                        prompt=model_prompt,
                        nii_num_slices=slices,
                        nii_axis=nii_axis,
                        position_window_tokens=position_window_tokens,
                        max_output_tokens=max_output_tokens,
                        preprocessor_max_input_tokens=preprocessor_max_input_tokens,
                        safety_margin_tokens=safety_margin_tokens,
                        minimum_output_tokens=minimum_output_tokens,
                        task_timeout=task_timeout,
                        modality=modality,
                        target_regions=target_regions,
                        output_schema=task.get("output_schema"),
                    )
                    combination_mode = "SEPARATE_OBSERVATIONS_TEXT_FUSION"
                    input_preprocessing["combination_mode"] = combination_mode
                input_preprocessing["processor"] = (token_budget or {}).get("processor_inputs")
            return {
                "task_id": task_id,
                "modality": modality,
                "artifact_ref": artifact_ref,
                "prompt": str(task["prompt"]),
                "raw_output": raw,
                "parsed_output": parsed,
                "status": "completed",
                "error": None,
                "duration_seconds": round(time.monotonic() - started, 3),
                "attempt_count": attempts,
                "effective_nii_num_slices": slices,
                "input_preprocessing": input_preprocessing,
                "combination_mode": combination_mode,
                "input_refs": [str(value.get("artifact_ref") or "") for value in task_inputs],
                "model_provenance": model_provenance,
                "token_budget": token_budget,
            }
        except torch.cuda.OutOfMemoryError:
            last_error = "HULU_CUDA_OOM"
            gc.collect()
            torch.cuda.empty_cache()
            if attempt >= retry_count or slices <= fallback_slices:
                break
            print(
                json.dumps(
                    {
                        "event": "hulu_oom_fallback",
                        "task_id": task_id,
                        "original_nii_num_slices": slices,
                        "fallback_nii_num_slices": fallback_slices,
                    }
                ),
                flush=True,
            )
            slices = fallback_slices
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            if isinstance(exc, HuluOutputError):
                raw = exc.raw
                raw_with_think = exc.raw_with_think
                token_budget = exc.token_budget
            last_error = _safe_error_code(exc)
            if isinstance(exc, HuluTokenBudgetError):
                token_budget = exc.diagnostics
            image_path = str(task.get("image_path") or "")
            error_message = str(exc)
            if image_path:
                error_message = error_message.replace(image_path, "<IMAGE_PATH>")
            print(
                json.dumps(
                    {
                        "event": "hulu_task_error",
                        "task_id": task_id,
                        "modality": modality,
                        "error_code": last_error,
                        "error_type": type(exc).__name__,
                        "error_message": error_message[:2000],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            break
    return {
        "task_id": task_id,
        "modality": modality,
        "artifact_ref": artifact_ref,
        "prompt": str(task.get("prompt") or ""),
        "raw_output": (raw or raw_with_think or "") or None,
        "parsed_output": None,
        "status": "failed",
        "error": last_error,
        "duration_seconds": round(time.monotonic() - started, 3),
        "attempt_count": attempts,
        "effective_nii_num_slices": slices,
        "input_preprocessing": input_preprocessing,
        "combination_mode": (
            "JOINT_MULTI_IMAGE" if len(task.get("inputs") or ()) > 1 else "SINGLE_IMAGE"
        ),
        "input_refs": [
            str(value.get("artifact_ref") or "") for value in (task.get("inputs") or ())
        ] or [artifact_ref],
        "model_provenance": model_provenance,
        "token_budget": token_budget,
    }


def _generate_hulu_output(
    *,
    processor: Any,
    model: Any,
    torch: Any,
    image_paths: list[str],
    prompt: str,
    nii_num_slices: int,
    nii_axis: int,
    position_window_tokens: int,
    max_output_tokens: int,
    preprocessor_max_input_tokens: int,
    safety_margin_tokens: int,
    minimum_output_tokens: int,
    task_timeout: int,
    modality: str,
    input_refs: list[str],
    target_regions: list[str] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    inputs = _processor_inputs(
        processor,
        image_paths=image_paths,
        prompt=_hulu_output_prompt(prompt, input_refs),
        nii_num_slices=nii_num_slices,
        nii_axis=nii_axis,
    )
    token_budget = _hulu_token_budget(
        inputs,
        position_window_tokens=position_window_tokens,
        max_output_tokens=max_output_tokens,
        preprocessor_max_input_tokens=preprocessor_max_input_tokens,
        safety_margin_tokens=safety_margin_tokens,
        minimum_output_tokens=minimum_output_tokens,
    )
    token_budget["processor_inputs"] = _processor_input_diagnostics(inputs)
    inputs = _move_inputs_to_model(inputs, model=model, torch=torch)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=token_budget["max_output_tokens"],
            do_sample=False,
            max_time=float(task_timeout),
        )
    raw_with_think = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        use_think=True,
    )[0].strip()
    raw = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        use_think=False,
    )[0].strip()
    try:
        parsed = _normalize_visual_output(
            _parse_json_object(raw),
            input_refs=input_refs,
        )
        _validate_visual_output(
            modality,
            parsed,
            input_refs=input_refs,
            target_regions=target_regions,
        )
        if output_schema is not None:
            try:
                Draft202012Validator(output_schema).validate(parsed)
            except ValidationError as exc:
                raise ValueError(f"HULU_OUTPUT_SCHEMA_MISMATCH:{exc.message}") from exc
    except ValueError as exc:
        raise HuluOutputError(
            _safe_error_code(exc),
            raw=raw,
            raw_with_think=raw_with_think,
            token_budget=token_budget,
        ) from exc
    return raw_with_think, raw, parsed, token_budget


def _separate_observation_text_fusion(
    *,
    processor: Any,
    model: Any,
    torch: Any,
    prepared_inputs: list[tuple[dict[str, Any], Any]],
    prompt: str,
    nii_num_slices: int,
    nii_axis: int,
    position_window_tokens: int,
    max_output_tokens: int,
    preprocessor_max_input_tokens: int,
    safety_margin_tokens: int,
    minimum_output_tokens: int,
    task_timeout: int,
    modality: str,
    target_regions: list[str] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    component_budgets: list[dict[str, Any]] = []
    component_raw: list[str] = []
    component_raw_with_think: list[str] = []
    for index, (metadata, prepared) in enumerate(prepared_inputs, start=1):
        role = str(metadata.get("role") or "unspecified")
        artifact_ref = str(metadata.get("artifact_ref") or "")
        focused_prompt = (
            f"{prompt}\nObserve only image input {index} with role {role}. "
            "Do not claim same-pass comparison with other images."
        )
        _raw_with_think, _raw, parsed, component_budget = _generate_hulu_output(
            processor=processor,
            model=model,
            torch=torch,
            image_paths=[prepared.image_path],
            prompt=focused_prompt,
            nii_num_slices=nii_num_slices,
            nii_axis=nii_axis,
            position_window_tokens=position_window_tokens,
            max_output_tokens=max_output_tokens,
            preprocessor_max_input_tokens=preprocessor_max_input_tokens,
            safety_margin_tokens=safety_margin_tokens,
            minimum_output_tokens=minimum_output_tokens,
            task_timeout=task_timeout,
            modality=modality,
            input_refs=[artifact_ref],
            target_regions=target_regions,
            output_schema=output_schema,
        )
        component_raw.append(f"[{artifact_ref}]\n{_raw}")
        component_raw_with_think.append(f"[{artifact_ref}]\n{_raw_with_think}")
        component_budgets.append({"artifact_ref": artifact_ref, **component_budget})
        observations.append(
            {
                "artifact_ref": artifact_ref,
                "role": role,
                "answer": str(parsed.get("answer") or ""),
                "findings": list(parsed.get("findings") or []),
                "observations": list(parsed.get("observations") or []),
                "limitations": [
                    str(value)
                    for value in list(parsed.get("limitations") or [])
                ],
            }
        )
    combined = _combine_separate_visual_outputs(modality, observations)
    combined_raw_with_think = "\n\n".join(component_raw_with_think)
    combined_raw = "\n\n".join(component_raw)
    token_budget = {
        "strategy": "MAX_REMAINING",
        "mode": "SEPARATE_OBSERVATIONS_TEXT_FUSION",
        "component_budgets": component_budgets,
        "processor_inputs": [
            {
                "artifact_ref": value.get("artifact_ref"),
                **dict(budget.get("processor_inputs") or {}),
            }
            for (value, _prepared), budget in zip(prepared_inputs, component_budgets)
        ],
    }
    _validate_visual_output(
        modality,
        combined,
        input_refs=[item["artifact_ref"] for item in observations],
        target_regions=target_regions,
    )
    if output_schema is not None:
        try:
            Draft202012Validator(output_schema).validate(combined)
        except ValidationError as exc:
            raise HuluOutputError(
                "HULU_OUTPUT_SCHEMA_MISMATCH",
                raw=combined_raw,
                raw_with_think=combined_raw_with_think,
                token_budget=token_budget,
            ) from exc
    return combined_raw_with_think, combined_raw, combined, token_budget


def _combine_separate_visual_outputs(
    modality: str,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries = [f"{item.get('role')}: {item.get('answer')}" for item in observations if str(item.get("answer") or "").strip()]
    limitation = (
        "The processor did not accept joint multi-image input. Images were observed "
        "separately and only their text summaries were combined; same-pass spatial "
        "comparison is unavailable."
    )
    combined: dict[str, Any] = {
        "answer": " | ".join(summaries) or "Separate observations were inconclusive.",
        "findings": [str(finding) for item in observations for finding in item.get("findings") or []],
        "observations": [observation for item in observations for observation in item.get("observations") or []],
        "used_inputs": [str(item.get("artifact_ref") or "") for item in observations],
        "limitations": [limitation, *[str(value) for item in observations for value in item.get("limitations") or []]],
    }
    _validate_visual_output(modality, combined, input_refs=[item["artifact_ref"] for item in observations])
    return combined


def _resolve_torch_dtype(torch: Any, dtype_name: str) -> Any:
    """Resolve configured dtype without coupling the worker to one deployment."""

    normalized = dtype_name.replace("torch.", "")
    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    normalized = aliases.get(normalized, normalized)
    if normalized == "auto":
        return "auto"
    dtype = getattr(torch, normalized, None)
    if dtype is None or normalized not in {"bfloat16", "float16", "float32"}:
        raise ValueError(f"HULU_DTYPE_UNSUPPORTED:{dtype_name}")
    return dtype


def _configure_processor_token_limit(
    processor: Any,
    *,
    target_limit: int,
    legacy_limit: int,
) -> dict[str, Any]:
    """Raise known processor/tokenizer limits and preserve an explicit audit."""

    if target_limit <= 0 or legacy_limit <= 0:
        raise ValueError("HULU_TOKEN_POLICY_INVALID")
    targets: list[tuple[str, Any]] = [("processor", processor)]
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        targets.append(("processor.tokenizer", tokenizer))
    changes: list[dict[str, Any]] = []
    observed: list[dict[str, Any]] = []
    for owner_name, owner in targets:
        for attribute in ("model_max_length", "max_length"):
            if not hasattr(owner, attribute):
                continue
            before = getattr(owner, attribute)
            observed.append({"owner": owner_name, "attribute": attribute, "value": before})
            if isinstance(before, int) and before <= legacy_limit:
                setattr(owner, attribute, target_limit)
                changes.append(
                    {
                        "owner": owner_name,
                        "attribute": attribute,
                        "before": before,
                        "after": target_limit,
                    }
                )
        init_kwargs = getattr(owner, "init_kwargs", None)
        if isinstance(init_kwargs, dict):
            before = init_kwargs.get("model_max_length")
            if isinstance(before, int) and before <= legacy_limit:
                init_kwargs["model_max_length"] = target_limit
                changes.append(
                    {
                        "owner": owner_name,
                        "attribute": "init_kwargs.model_max_length",
                        "before": before,
                        "after": target_limit,
                    }
                )
    tokenizer_limit = getattr(tokenizer, "model_max_length", None) if tokenizer is not None else None
    if isinstance(tokenizer_limit, int) and tokenizer_limit < target_limit:
        raise ValueError(
            f"HULU_PREPROCESSOR_LIMIT_NOT_APPLIED:actual={tokenizer_limit}:target={target_limit}"
        )
    return {
        "target_limit_tokens": target_limit,
        "legacy_limit_tokens": legacy_limit,
        "legacy_limit_detected": any(item.get("value") == legacy_limit for item in observed),
        "observed": observed,
        "changes": changes,
        "effective_tokenizer_model_max_length": tokenizer_limit,
    }


def _hulu_token_budget(
    inputs: dict[str, Any],
    *,
    position_window_tokens: int,
    max_output_tokens: int,
    preprocessor_max_input_tokens: int,
    safety_margin_tokens: int,
    minimum_output_tokens: int,
) -> dict[str, Any]:
    """Budget from the actual processor output, including expanded visual tokens."""

    if (
        position_window_tokens <= 0
        or max_output_tokens <= 0
        or preprocessor_max_input_tokens <= 0
        or safety_margin_tokens < 0
        or minimum_output_tokens <= 0
    ):
        raise ValueError("HULU_TOKEN_POLICY_INVALID")
    input_tokens, source_lengths = _processed_sequence_length(inputs)
    if input_tokens > preprocessor_max_input_tokens:
        raise HuluTokenBudgetError(
            "HULU_PREPROCESSOR_INPUT_LIMIT_EXCEEDED",
            {
                "strategy": "MAX_REMAINING",
                "input_tokens": input_tokens,
                "input_token_sources": source_lengths,
                "preprocessor_max_input_tokens": preprocessor_max_input_tokens,
                "reason": "PREPROCESSOR_INPUT_LIMIT_EXCEEDED",
            },
        )
    remaining = position_window_tokens - input_tokens - safety_margin_tokens
    effective = min(max_output_tokens, remaining)
    diagnostics = {
        "strategy": "MAX_REMAINING",
        "input_tokens": input_tokens,
        "input_token_sources": source_lengths,
        "complete_multimodal_input_counted_after_processor": True,
        "position_window_tokens": position_window_tokens,
        "model_output_limit_tokens": max_output_tokens,
        "preprocessor_max_input_tokens": preprocessor_max_input_tokens,
        "safety_margin_tokens": safety_margin_tokens,
        "remaining_window_tokens": remaining,
        "max_output_tokens": effective,
        "budget_formula": "min(model_output_limit, position_window-complete_input-safety_margin)",
    }
    if effective <= 1 or effective < minimum_output_tokens:
        diagnostics["reason"] = "INSUFFICIENT_REMAINING_OUTPUT_WINDOW"
        raise HuluTokenBudgetError("HULU_CONTEXT_LIMIT_EXCEEDED", diagnostics)
    return diagnostics


def _slice_audit(metadata: dict[str, Any], *, slices: int, axis: int) -> dict[str, Any]:
    value = dict(metadata)
    shape = value.get("output_shape")
    if isinstance(shape, list) and len(shape) == 3 and 0 <= axis < 3:
        available = int(shape[axis])
        value.update({
            "processor_slice_axis": axis,
            "processor_axis_length": available,
            "processor_requested_slice_count": int(slices),
            "processor_effective_slice_count_upper_bound": min(int(slices), available),
            "slice_coverage_claim": (
                "sampled overview, not all source slices"
                if slices < available else "all axis positions available to processor"
            ),
        })
    return value


def _processor_input_diagnostics(inputs: dict[str, Any]) -> dict[str, Any]:
    shapes: dict[str, list[int]] = {}
    grid_values: dict[str, Any] = {}
    for key, value in inputs.items():
        shape = getattr(value, "shape", None)
        if shape is not None:
            shapes[str(key)] = [int(item) for item in shape]
        if "grid" in str(key).lower() and hasattr(value, "detach"):
            try:
                grid_values[str(key)] = value.detach().cpu().tolist()
            except (RuntimeError, TypeError, ValueError):
                pass
    return {
        "tensor_shapes": shapes,
        "visual_grid_values": grid_values,
        "measured_after_processor": True,
    }


def _processed_sequence_length(inputs: dict[str, Any]) -> tuple[int, dict[str, int]]:
    """Return the model position length from processor-emitted token tensors."""

    lengths: dict[str, int] = {}
    for key in ("input_ids", "attention_mask"):
        value = inputs.get(key)
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 0:
            lengths[key] = int(shape[-1])
            continue
        if isinstance(value, (list, tuple)):
            if value and isinstance(value[0], (list, tuple)):
                lengths[key] = max(len(row) for row in value)
            else:
                lengths[key] = len(value)
    if not lengths:
        raise ValueError("HULU_PROCESSOR_TOKEN_COUNT_UNAVAILABLE")
    return max(lengths.values()), lengths


def _move_inputs_to_model(
    inputs: dict[str, Any],
    *,
    model: Any,
    torch: Any,
) -> dict[str, Any]:
    """Move tensors to the model device without corrupting integer token IDs."""

    moved: dict[str, Any] = {}
    model_dtype = getattr(model, "dtype", None)
    for key, value in inputs.items():
        if not hasattr(value, "to"):
            moved[key] = value
        elif model_dtype is not None and torch.is_floating_point(value):
            moved[key] = value.to(device=model.device, dtype=model_dtype)
        else:
            moved[key] = value.to(device=model.device)
    return moved


def _processor_inputs(
    processor: Any,
    *,
    image_paths: list[str] | None = None,
    image_path: str | None = None,
    prompt: str,
    nii_num_slices: int,
    nii_axis: int,
) -> dict[str, Any]:
    image_paths = list(image_paths or ([image_path] if image_path else []))
    if not image_paths:
        raise ValueError("HULU_PROCESSOR_CONTRACT_UNSUPPORTED:NO_IMAGE_INPUT")
    def image_item(value: str) -> dict[str, Any]:
        lowered = value.lower()
        if lowered.endswith((".nii", ".nii.gz")):
            return {"type": "3d", "3d": {"image_path": value, "nii_num_slices": nii_num_slices, "nii_axis": nii_axis}}
        return {"type": "image", "image": {"image_path": value}}

    conversation = [
        {
            "role": "user",
            "content": [
                *[image_item(image_path) for image_path in image_paths],
                {"type": "text", "text": prompt},
            ],
        }
    ]
    try:
        value = processor(
            conversation=conversation,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    except (TypeError, ValueError) as exc:
        code = (
            "HULU_MULTI_IMAGE_CONTRACT_UNSUPPORTED"
            if len(image_paths) > 1
            else "HULU_PROCESSOR_CONTRACT_UNSUPPORTED"
        )
        raise ValueError(
            f"{code}:{type(exc).__name__}:{exc}"
        ) from exc
    return dict(value)


def _visual_context_prompt(prompt: str, inputs: list[dict[str, Any]]) -> str:
    context = [{
        "artifact_ref": value.get("artifact_ref"),
        "role": value.get("role"),
        "source_kind": value.get("source_kind"),
        "modality": value.get("modality"),
        "space": value.get("space"),
        "region": value.get("region"),
        "qc_status": value.get("qc_status"),
        "display": value.get("display") or {},
    } for value in inputs]
    return f"{prompt.rstrip()}\n\n模型输入图像说明：{json.dumps(context, ensure_ascii=False)}"


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise ValueError("HULU_NON_JSON_OUTPUT") from None
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            raise ValueError("HULU_NON_JSON_OUTPUT") from None
    if not isinstance(value, dict):
        raise ValueError("HULU_OUTPUT_NOT_OBJECT")
    return value


def _hulu_output_prompt(prompt: str, input_refs: list[str]) -> str:
    refs = [str(value).strip() for value in input_refs]
    if not refs or any(not value for value in refs):
        raise ValueError("HULU_INPUT_REFERENCE_INVALID")
    contract = (
        "输出必须是一个 JSON 对象，并严格使用以下格式："
        "answer 是非空字符串；findings 和 limitations 是字符串数组；"
        "observations 是结构化观察数组，每条必须包含 artifact_ref、modality、region、laterality、"
        "assessability、observation、visual_evidence、confidence、qc_issues。"
        "laterality 只能是 LEFT、RIGHT、BILATERAL、MIDLINE、NOT_APPLICABLE 或 UNKNOWN；"
        "assessability 只能是 ASSESSABLE、PARTIAL 或 NOT_ASSESSABLE；"
        "confidence 只能是 HIGH、MODERATE 或 LOW；qc_issues 是字符串数组。"
        "必须针对每个实际输入及其模型输入图像说明中的每个目标脑区分别生成一条 observation；"
        "能够观察时写明具体结构、分布、左右差异和可见依据，不能可靠观察时使用 NOT_ASSESSABLE 并在 observation、visual_evidence 中说明原因，不能用笼统总结代替逐项观察。"
        "used_inputs 是图像引用字符串数组。"
        f"本次实际送入推理的图像引用按顺序为 {json.dumps(refs, ensure_ascii=False)}；"
        "used_inputs 必须逐字使用这些引用，不要使用模态、方向或图像描述对象代替。"
    )
    return f"{prompt.rstrip()}\n\n{contract}"


def _normalize_visual_output(value: dict[str, Any], *, input_refs: list[str]) -> dict[str, Any]:
    refs = [str(item).strip() for item in input_refs]
    if not refs or any(not item for item in refs):
        raise ValueError("HULU_INPUT_REFERENCE_INVALID")

    normalized = dict(value)
    if not _is_string_list(normalized.get("findings")):
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")

    limitations = normalized.get("limitations", [])
    if not _is_string_list(limitations):
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    normalized["limitations"] = _deduplicate(limitations)

    observations = normalized.get("observations")
    if not isinstance(observations, list) or not observations or any(not isinstance(item, dict) for item in observations):
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    if any(str(item.get("artifact_ref") or "") not in refs for item in observations):
        raise ValueError("HULU_OUTPUT_REFERENCE_INVALID")
    observed_refs = {str(item.get("artifact_ref") or "") for item in observations}
    if set(refs) - observed_refs:
        raise ValueError("HULU_OUTPUT_COVERAGE_INCOMPLETE")

    used_inputs = normalized.get("used_inputs")
    if not (_is_string_list(used_inputs) and used_inputs == refs):
        normalized["used_inputs"] = refs
    return normalized


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _deduplicate(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _validate_visual_output(
    modality: str,
    value: dict[str, Any],
    *,
    input_refs: list[str] | None = None,
    target_regions: list[str] | None = None,
) -> None:
    required = {"answer", "findings", "observations", "used_inputs", "limitations"}
    if not required.issubset(value):
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    if not str(value.get("answer") or "").strip() or any(
        not _is_string_list(value.get(key)) for key in ("findings", "used_inputs", "limitations")
    ):
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    observations = value.get("observations")
    required_observation = {
        "artifact_ref", "modality", "region", "laterality", "assessability",
        "observation", "visual_evidence", "confidence", "qc_issues",
    }
    if not isinstance(observations, list) or not observations:
        raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != required_observation:
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if observation.get("modality") not in {"MRI", "ABETA_PET", "FDG_PET"}:
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if modality in {"MRI", "ABETA_PET", "FDG_PET"} and observation.get("modality") != modality:
            raise ValueError("HULU_OUTPUT_MODALITY_INVALID")
        if observation.get("laterality") not in {"LEFT", "RIGHT", "BILATERAL", "MIDLINE", "NOT_APPLICABLE", "UNKNOWN"}:
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if observation.get("assessability") not in {"ASSESSABLE", "PARTIAL", "NOT_ASSESSABLE"}:
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if observation.get("confidence") not in {"HIGH", "MODERATE", "LOW"}:
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if not all(str(observation.get(key) or "").strip() for key in ("artifact_ref", "region", "observation", "visual_evidence")):
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
        if not _is_string_list(observation.get("qc_issues")):
            raise ValueError("HULU_OUTPUT_SCHEMA_MISMATCH")
    if input_refs:
        expected_regions = {_visual_key(value) for value in target_regions or [] if str(value).strip()}
        if expected_regions:
            missing: dict[str, list[str]] = {}
            for ref in input_refs:
                observed_regions = {
                    _visual_key(item.get("region"))
                    for item in observations
                    if item.get("artifact_ref") == ref and str(item.get("region") or "").strip()
                }
                absent = sorted(expected_regions - observed_regions)
                if absent:
                    missing[str(ref)] = absent
            if missing:
                raise ValueError(f"HULU_OUTPUT_COVERAGE_INCOMPLETE:{json.dumps(missing, ensure_ascii=False)}")
    forbidden = {"abeta_positive", "abeta_negative", "final_diagnosis", "diagnosis"}
    if forbidden.intersection(value):
        raise ValueError("HULU_OUTPUT_FORBIDDEN_CLASSIFICATION")


def _visual_key(value: Any) -> str:
    return "_".join(str(value or "").strip().upper().replace("-", " ").split())


def _safe_error_code(exc: Exception) -> str:
    text = str(exc)
    known = (
        "HULU_PROCESSOR_CONTRACT_UNSUPPORTED",
        "HULU_MULTI_IMAGE_CONTRACT_UNSUPPORTED",
        "HULU_NIFTI_SOURCE_NOT_FOUND",
        "HULU_NIFTI_UNREADABLE",
        "HULU_NIFTI_DIMENSION_UNSUPPORTED",
        "HULU_IMAGE_FORMAT_UNSUPPORTED",
        "HULU_2D_IMAGE_UNREADABLE",
        "HULU_NON_JSON_OUTPUT",
        "HULU_OUTPUT_NOT_OBJECT",
        "HULU_OUTPUT_SCHEMA_MISMATCH",
        "HULU_OUTPUT_FORBIDDEN_CLASSIFICATION",
        "HULU_TOKEN_POLICY_INVALID",
        "HULU_PREPROCESSOR_LIMIT_NOT_APPLIED",
        "HULU_PREPROCESSOR_INPUT_LIMIT_EXCEEDED",
        "HULU_PROCESSOR_TOKEN_COUNT_UNAVAILABLE",
        "HULU_CONTEXT_LIMIT_EXCEEDED",
        "HULU_INPUT_REFERENCE_INVALID",
        "HULU_OUTPUT_REFERENCE_INVALID",
        "HULU_OUTPUT_MODALITY_INVALID",
        "HULU_OUTPUT_COVERAGE_INCOMPLETE",
    )
    return next((code for code in known if text.startswith(code)), f"HULU_{type(exc).__name__.upper()}")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name}_REQUIRED")
    return value


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ready", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
