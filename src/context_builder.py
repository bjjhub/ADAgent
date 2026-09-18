from __future__ import annotations

import json
import re
from typing import Any

from src.case_state import CaseState


def build_planner_context(
    state: CaseState,
    *,
    background: dict[str, Any],
    available_tools: list[dict[str, Any]],
    workflow: dict[str, Any],
    context_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recent_count = int((context_config or {}).get("recent_full_rounds", 3))
    recent_history = _recent_history(state.history, recent_count)
    latest = [_context_result(item) for item in state.results[-2:]]
    latest_ids = {str(item.get("result_id")) for item in latest}
    older = state.results[:-2]
    relevant = [
        _context_result(item)
        for item in _relevant_results(state.open_questions, older, recent_history)
        if str(item.get("result_id")) not in latest_ids
    ]
    return {
        "task": "依据当前病例真实资料动态调查并形成 AD/MCI/CN 暂定分类",
        "background": background,
        "clinical": state.clinical,
        "latest_results": latest,
        "relevant_previous_results": relevant,
        "result_index": [_result_index(item) for item in state.results],
        "files": state.public_files(),
        "assessment": state.assessment,
        "open_questions": state.open_questions,
        "recent_history": recent_history,
        "history_summary": state.history_summary,
        "available_tools": available_tools,
        "remaining_budget": {
            "rounds": max(0, int(workflow.get("max_rounds", 16)) - state.counters["rounds"]),
            "tool_calls": max(0, int(workflow.get("max_tool_calls", 24)) - state.counters["tool_calls"]),
            "reflection_calls": max(0, int(workflow.get("max_reflection_calls", 2)) - state.counters["reflection_calls"]),
        },
    }


def compact_history(state: CaseState, *, recent_full_rounds: int) -> None:
    recent = _recent_history(state.history, recent_full_rounds)
    recent_ids = {id(item) for item in recent}
    older = [item for item in state.history if id(item) not in recent_ids]
    if not older:
        return
    results = {str(item.get("result_id")): item for item in state.results}
    summaries: list[str] = []
    for item in older:
        result_id = str(item.get("result_id") or "")
        result = results.get(result_id)
        detail = _result_summary(result) if result else str(item.get("reason") or "")
        label = item.get("tool") or item.get("decision")
        summaries.append(f"轮次{item.get('round')} {label} {item.get('status') or ''} {result_id}: {detail}".strip())
    if state.open_questions:
        summaries.append("未解决问题：" + "；".join(state.open_questions))
    state.history_summary = "；".join(summaries)


def _relevant_results(
    questions: list[str],
    results: list[dict[str, Any]],
    recent_history: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not results:
        return []
    recent_focus = [
        json.dumps({
            "question": item.get("question"),
            "reason": item.get("reason"),
            "parameters": item.get("parameters"),
            "result_id": item.get("result_id"),
        }, ensure_ascii=False)
        for item in recent_history or []
    ]
    focus = [*questions, *recent_focus]
    ignored = {
        "result", "result_id", "status", "tool", "question", "reason", "parameters",
        "completed", "failed", "reused", "read", "analyze", "quantify", "null", "none",
    }
    terms = {
        term.casefold() for text in focus for term in _terms(str(text))
        if term.casefold() not in ignored
    }
    explicit_ids = {term for term in terms if term.startswith("result_")}
    selected: list[dict[str, Any]] = []
    for result in results:
        content = result.get("content") or {}
        searchable = json.dumps({
            "result_id": result.get("result_id"),
            "tool": result.get("tool"),
            "question": result.get("question"),
            "modality": content.get("modality"),
            "regions": content.get("available_regions") or [
                row.get("region") for row in content.get("measurements") or [] if isinstance(row, dict)
            ],
            "summary": _result_summary(result),
        }, ensure_ascii=False).casefold()
        result_id = str(result.get("result_id") or "").casefold()
        if result_id in explicit_ids or any(term in searchable for term in terms if len(term) >= 2):
            selected.append(result)
    return (selected or results[-3:])[-8:]


def _terms(text: str) -> list[str]:
    values = re.findall(r"result_\d+|[A-Za-z][A-Za-z0-9_]+|[\u4e00-\u9fff]+", text)
    terms: list[str] = []
    for value in values:
        terms.append(value)
        if re.fullmatch(r"[\u4e00-\u9fff]+", value) and len(value) > 2:
            terms.extend(value[index:index + 2] for index in range(len(value) - 1))
    aliases = {
        "脑室": ["ventricle"], "海马": ["hippocampus"], "内嗅": ["entorhinal"],
        "颞叶": ["temporal"], "额叶": ["frontal"], "顶叶": ["parietal"],
        "楔前叶": ["precuneus"], "淀粉样": ["abeta"], "代谢": ["fdg"],
        "磁共振": ["mri"], "参考区": ["reference_region"], "配准": ["registration"],
    }
    for label, mapped in aliases.items():
        if label in text:
            terms.extend(mapped)
    return list(dict.fromkeys(term for term in terms if len(term) >= 2))


def _result_index(result: dict[str, Any]) -> dict[str, Any]:
    content = result.get("content") or {}
    rows = content.get("all_measurements") or content.get("measurements") or content.get("roi_measurements") or []
    available = content.get("available_regions") or sorted({
        str(row.get("region")) for row in rows if isinstance(row, dict) and row.get("region")
    })
    return {
        "result_id": result.get("result_id"),
        "tool": result.get("tool"),
        "status": result.get("status"),
        "description": _result_summary(result),
        "measurement_count": len(rows) if isinstance(rows, list) else 0,
        "available_regions": available,
        "qc_summary": _qc_summary(content.get("qc") or content.get("registration_qc") or content.get("qc_status")),
        "limitations": result.get("limitations") or [],
    }


def _context_result(result: dict[str, Any]) -> dict[str, Any]:
    value = dict(result)
    content = dict(value.get("content") or {})
    if "all_measurements" in content:
        content["complete_measurement_count"] = len(content["all_measurements"])
        content.pop("all_measurements", None)
    value["content"] = content
    return value


def _recent_history(history: list[dict[str, Any]], round_count: int) -> list[dict[str, Any]]:
    if round_count <= 0 or not history:
        return []
    rounds: list[Any] = []
    for item in reversed(history):
        value = item.get("round")
        if value not in rounds:
            rounds.append(value)
        if len(rounds) >= round_count:
            break
    selected = set(rounds)
    return [item for item in history if item.get("round") in selected]


def _result_summary(result: dict[str, Any] | None) -> str:
    if not result:
        return "无可用结果说明"
    content = result.get("content") or {}
    if result.get("status") == "FAILED":
        return f"失败 {content.get('error_code') or ''}: {content.get('message') or '未提供原因'}".strip()
    rows = content.get("measurements") or []
    measurements = []
    for row in rows[:3] if isinstance(rows, list) else []:
        if isinstance(row, dict):
            measurements.append(
                f"{row.get('region')}/{row.get('metric')}={row.get('value')} {row.get('unit') or ''}".strip()
            )
    if measurements:
        return "；".join(measurements)
    facts = content.get("facts")
    if isinstance(facts, dict) and facts:
        return "；".join(f"{key}={value}" for key, value in list(facts.items())[:6])
    for key in ("answer", "message"):
        if str(content.get(key) or "").strip():
            return str(content[key])[:360]
    regions = content.get("available_regions") or []
    if regions:
        return f"可读取 {len(regions)} 个脑区；当前问题：{result.get('question') or '未提供'}"
    return str(result.get("question") or "结果已保存")[:360]


def _qc_summary(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    summary: dict[str, Any] = {}
    for key, item in value.items():
        normalized = str(key).casefold()
        if normalized in {"status", "overall_status", "registration_status", "interpretation_scope"}:
            summary[str(key)] = item
        elif isinstance(item, dict):
            nested = _qc_summary(item)
            if nested:
                summary[str(key)] = nested
        if len(summary) >= 12:
            break
    return summary
