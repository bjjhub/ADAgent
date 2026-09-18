from __future__ import annotations

import csv
import logging
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from src.config_loader import redacted_snapshot, resolve_path
from src.domain import CaseSpec
from src.errors import ADagentError, ConfigError
from src.input_loader import load_batch_cases, load_single_case
from src.io_utils import safe_component, write_json
from src.model_gateway import StructuredModelGateway
from src.skill_registry import WorkbenchSkillRegistry
from src.dynamic_workflow import execute_case


LOGGER = logging.getLogger("adagent")
SUMMARY_FIELDS = (
    "case_id", "visit_id", "candidate_class", "diagnostic_reason", "run_status",
    "missing_information", "error_reason", "elapsed_seconds", "result_path",
)


class ADApplication:
    def __init__(self, project_root: Path, config: dict[str, Any]) -> None:
        self.project_root = project_root
        self.config = config
        output_root = resolve_path(project_root, config.get("paths", {}).get("output_root"), allow_empty=False)
        name = config.get("runtime", {}).get("run_name") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.run_dir = output_root / safe_component(str(name))
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self._configure_logging()

    def run(self) -> int:
        mode = self.config["runtime"]["mode"]
        LOGGER.info("ADagent 启动 mode=%s run_dir=%s", mode, self.run_dir)
        startup = self._startup_check()
        write_json(self.run_dir / "startup_check.json", startup)
        blocking = [item for item in startup["checks"] if item["severity"] == "BLOCKING"]
        if blocking:
            LOGGER.error("启动检查失败: %s", blocking)
            return 2
        if mode == "single":
            case = load_single_case(self.project_root, self.config)
            result = self._run_one(case)
            LOGGER.info("单病例完成: %s -> %s", case.case_id, result.get("run_status"))
            return 0 if result.get("run_status") != "FAILED" else 1
        return self._run_batch()

    def _startup_check(self) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        try:
            import yaml  # noqa: F401
            checks.append({"name": "PyYAML", "status": "AVAILABLE", "severity": "INFO"})
        except ImportError:
            checks.append({"name": "PyYAML", "status": "MISSING", "severity": "BLOCKING", "location": "requirements.txt"})
        backend = self.config.get("tools", {}).get("backend")
        registry = WorkbenchSkillRegistry(self.config)
        checks.append({"name": "workbench_skill_registry", "status": "AVAILABLE", "skill_count": len(registry.ids), "severity": "INFO", "location": "config/tools.yaml"})
        if backend == "command_service":
            ready = bool(self.config.get("tools", {}).get("command_service", {}).get("command"))
            checks.append({"name": "command_service", "status": "CONFIGURED" if ready else "MISSING", "severity": "INFO" if ready else "BLOCKING", "location": "config/tools.yaml:tools.command_service.command"})
        elif backend == "remote_quantitative":
            model_cfg = self.config.get("models", {})
            ready = bool(model_cfg.get("enabled") and model_cfg.get("backend") == "workbench_remote")
            checks.append({
                "name": "remote_quantitative_route",
                "status": "CONFIGURED" if ready else "MISSING",
                "severity": "INFO" if ready else "BLOCKING",
                "location": "config/models.yaml:models.base_url",
            })
        model_cfg = self.config.get("models", {})
        if model_cfg.get("enabled"):
            health = StructuredModelGateway(self.config, self.run_dir / "startup_model_check").health()
            checks.append({"name": "model_service", **health, "severity": "INFO" if health["status"] == "AVAILABLE" or model_cfg.get("allow_configured_fallback") else "BLOCKING", "location": "config/models.yaml"})
        else:
            checks.append({"name": "model_service", "status": "DISABLED", "severity": "INFO" if model_cfg.get("allow_configured_fallback") else "BLOCKING", "location": "config/models.yaml"})
        return {"status": "PASS" if not any(item["severity"] == "BLOCKING" for item in checks) else "FAIL", "checks": checks}

    def _run_batch(self) -> int:
        cases, issues = load_batch_cases(self.project_root, self.config)
        write_json(self.run_dir / "manifest_check.json", {"case_count": len(cases), "issues": issues})
        summary_path = self.run_dir / "summary.csv"
        rows: list[dict[str, Any]] = []
        for issue in issues:
            rows.append({"case_id": f"ROW_{issue['row']}", "visit_id": "", "candidate_class": "", "diagnostic_reason": "", "run_status": "MANIFEST_FAILED", "missing_information": "", "error_reason": f"{issue['code']}: {issue['message']}", "elapsed_seconds": 0, "result_path": ""})
        self._write_summary(summary_path, rows)
        for case in cases:
            result = self._run_one(case)
            rows.append(self._summary_row(case, result))
            self._write_summary(summary_path, rows)
        failed = sum(1 for row in rows if row["run_status"] in {"FAILED", "MANIFEST_FAILED"})
        LOGGER.info("批量完成: 总数=%s 失败=%s summary=%s", len(rows), failed, summary_path)
        return 0 if len(rows) > failed else 1

    def _run_one(self, case: CaseSpec) -> dict[str, Any]:
        identity = f"{safe_component(case.case_id)}__{safe_component(case.visit_id)}"
        case_dir = self.run_dir / "cases" / identity
        case_dir.mkdir(parents=True, exist_ok=True)
        with _case_log(case_dir / "run.log"):
            LOGGER.info("病例开始 case=%s visit=%s", case.case_id, case.visit_id)
            try:
                result = execute_case(self.project_root, self.config, case, case_dir)
            except Exception as exc:
                LOGGER.exception("病例失败 case=%s", case.case_id)
                result = _failure_result(case, exc)
                write_json(case_dir / "result.json", result)
                (case_dir / "report.md").write_text(_failure_report(result), encoding="utf-8")
                if not (case_dir / "input_manifest.json").exists():
                    write_json(case_dir / "input_manifest.json", {"case_id": case.case_id, "visit_id": case.visit_id, "configured_inputs": case.public(), "preflight_failed": True})
                if not (case_dir / "resolved_config.json").exists():
                    write_json(case_dir / "resolved_config.json", redacted_snapshot(self.config))
                for artifact in ("skill_registry", "background", "reflection", "state", "files"):
                    target = case_dir / f"{artifact}.json"
                    if not target.exists():
                        write_json(target, {"source": "NOT_GENERATED_DUE_TO_PREFLIGHT_FAILURE", "error_code": result["stop_reason"]})
                (case_dir / "steps").mkdir(exist_ok=True)
            result["case_result_dir"] = str(case_dir)
            write_json(case_dir / "result.json", result)
            LOGGER.info("病例结束 case=%s status=%s", case.case_id, result.get("run_status"))
            return result

    @staticmethod
    def _summary_row(case: CaseSpec, result: dict[str, Any]) -> dict[str, Any]:
        errors = result.get("failed_steps") or []
        return {
            "case_id": case.case_id,
            "visit_id": case.visit_id or "",
            "candidate_class": result.get("candidate_class") or "",
            "diagnostic_reason": result.get("diagnostic_reason") or "",
            "run_status": result.get("run_status") or "UNKNOWN",
            "missing_information": "|".join(result.get("missing_information") or []),
            "error_reason": "|".join(f"{item.get('code')}: {item.get('message')}" for item in errors),
            "elapsed_seconds": result.get("elapsed_seconds", 0),
            "result_path": str(Path(result.get("case_result_dir", "")) / "result.json") if result.get("case_result_dir") else "",
        }

    @staticmethod
    def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _configure_logging(self) -> None:
        LOGGER.setLevel(getattr(logging, str(self.config.get("runtime", {}).get("log_level", "INFO")).upper(), logging.INFO))
        LOGGER.handlers.clear()
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        run_file = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        run_file.setFormatter(formatter)
        LOGGER.addHandler(console)
        LOGGER.addHandler(run_file)


@contextmanager
def _case_log(path: Path) -> Iterator[None]:
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    try:
        yield
    finally:
        LOGGER.removeHandler(handler)
        handler.close()


def _failure_result(case: CaseSpec, exc: Exception) -> dict[str, Any]:
    code = getattr(exc, "code", type(exc).__name__.upper())
    location = getattr(exc, "location", None)
    return {
        "case_id": case.case_id,
        "visit_id": case.visit_id,
        "candidate_class": None,
        "candidate_scope": "研究用途 AD/MCI/CN 候选分类，不是临床确诊",
        "diagnostic_reason": "运行失败，未形成有效判断。",
        "supporting_evidence": [],
        "conflicting_evidence": [],
        "missing_information": [],
        "limitations": ["本次执行失败，不能把缺失结果解释为阴性。"],
        "run_status": "FAILED",
        "stop_reason": str(code),
        "failed_steps": [{"step_id": None, "code": str(code), "message": str(exc), "location": location}],
        "elapsed_seconds": 0,
    }


def _failure_report(result: dict[str, Any]) -> str:
    error = result["failed_steps"][0]
    return f"""# AD 辅助诊断报告

病例：{result['case_id']}  
运行状态：FAILED

本次执行失败，未形成 AD/MCI/CN 候选判断。

错误：`{error['code']}` - {error['message']}  
位置：{error.get('location') or '未提供'}

本结果不构成临床确诊或治疗建议。
"""
