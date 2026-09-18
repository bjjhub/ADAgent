from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from src.errors import ConfigError, ToolError


VALID_ACTIONS = {"READ", "COMPARE", "COMPUTE", "VISUAL", "INTERPRET"}
VALID_TARGETS = {"LOCAL_HANDLER", "QUANTITATIVE_WORKER", "HULU", "MEDGEMMA"}


@dataclass(frozen=True)
class SkillDescriptor:
    skill_id: str
    action_kind: str
    execution_target: str
    supported_modalities: tuple[str, ...]
    required_modalities: tuple[str, ...]
    description: str
    parameter_schema: dict[str, Any]
    reuse_rule: str
    planner_visible: bool

    def public(self, *, available_modalities: set[str], enabled_targets: set[str]) -> dict[str, Any]:
        missing = sorted(set(self.required_modalities) - available_modalities)
        target_disabled = self.execution_target not in enabled_targets
        available = not missing and not target_disabled
        reason = None
        if target_disabled:
            reason = f"{self.execution_target}_BACKEND_NOT_CONFIGURED"
        elif missing:
            reason = "REQUIRED_MODALITIES_MISSING:" + ",".join(missing)
        return {
            "tool": self.skill_id,
            "skill_id": self.skill_id,
            "supported_modalities": list(self.supported_modalities),
            "description": self.description,
            "parameters": self.parameter_schema,
            "when_to_reuse": self.reuse_rule,
            "availability": "READY" if available else "NOT_AVAILABLE",
            "unavailable_reason": reason,
        }


class WorkbenchSkillRegistry:
    """独立复刻 Workbench SkillDescriptor 注册合同，不导入旧工程。"""

    def __init__(self, config: dict[str, Any]) -> None:
        raw = config.get("tools", {}).get("registry", [])
        if not isinstance(raw, list) or not raw:
            raise ConfigError("SKILL_REGISTRY_EMPTY", "tools.registry 必须包含 Workbench Skill 描述符", location="config/tools.yaml:tools.registry")
        self._skills: dict[str, SkillDescriptor] = {}
        schemas = config.get("tools", {}).get("parameter_schemas", {})
        bindings = config.get("tools", {}).get("parameter_schema_bindings", {})
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ConfigError("SKILL_DESCRIPTOR_INVALID", f"第 {index + 1} 个 Skill 不是对象", location="config/tools.yaml:tools.registry")
            skill_id = str(item.get("tool") or item.get("skill_id") or "").strip()
            if not skill_id or skill_id in self._skills:
                raise ConfigError("SKILL_ID_INVALID", f"Skill ID 为空或重复: {skill_id!r}", location="config/tools.yaml:tools.registry")
            action = str(item.get("action_kind") or "").upper()
            target = str(item.get("execution_target") or "LOCAL_HANDLER").upper()
            if action not in VALID_ACTIONS or target not in VALID_TARGETS:
                raise ConfigError("SKILL_CONTRACT_INVALID", f"{skill_id} 的 action_kind/execution_target 无效", location="config/tools.yaml:tools.registry")
            schema_name = str(item.get("parameter_schema_ref") or bindings.get(skill_id) or "")
            if schema_name and schema_name not in schemas:
                raise ConfigError("SKILL_PARAMETER_SCHEMA_MISSING", f"{skill_id} 引用不存在的参数 Schema: {schema_name}", location="config/tools.yaml:tools.parameter_schemas")
            parameter_schema = dict(item.get("parameter_schema") or schemas.get(schema_name) or {"type": "object", "additionalProperties": False})
            try:
                Draft202012Validator.check_schema(parameter_schema)
            except SchemaError as exc:
                raise ConfigError("SKILL_PARAMETER_SCHEMA_INVALID", f"{skill_id} 参数 Schema 无效: {exc.message}", location="config/tools.yaml:tools.parameter_schemas") from exc
            self._skills[skill_id] = SkillDescriptor(
                skill_id=skill_id,
                action_kind=action,
                execution_target=target,
                supported_modalities=tuple(str(v).upper() for v in item.get("supported_modalities", [])),
                required_modalities=tuple(str(v).upper() for v in item.get("required_modalities", [])),
                description=str(item.get("description") or ""),
                parameter_schema=parameter_schema,
                reuse_rule=str(item.get("reuse_rule") or "已有等价结果时复用。"),
                planner_visible=bool(item.get("planner_visible", True)),
            )

    def require(self, skill_id: str) -> SkillDescriptor:
        try:
            return self._skills[skill_id]
        except KeyError:
            raise ToolError("SKILL_NOT_REGISTERED", f"Workbench Skill 未注册: {skill_id}") from None

    def catalog(self, *, available_modalities: set[str], enabled_targets: set[str], planner_only: bool = False) -> list[dict[str, Any]]:
        values = [
            item.public(available_modalities=available_modalities, enabled_targets=enabled_targets)
            for item in self._skills.values()
            if not planner_only or item.planner_visible
        ]
        return values

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._skills)


def enabled_execution_targets(config: dict[str, Any]) -> set[str]:
    targets = {"LOCAL_HANDLER"}
    tools = config.get("tools", {})
    backend = tools.get("backend")
    if backend in {"remote_quantitative", "command_service"}:
        targets.add("QUANTITATIVE_WORKER")
    remote = config.get("models", {}).get("remote", {})
    remote_backend = config.get("models", {}).get("backend") == "workbench_remote"
    if config.get("models", {}).get("enabled") and remote_backend and remote.get("hulu", {}).get("enabled", True):
        targets.add("HULU")
    if config.get("models", {}).get("enabled") and remote_backend and remote.get("medgemma", {}).get("enabled", True):
        targets.add("MEDGEMMA")
    return targets
