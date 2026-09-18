from __future__ import annotations


class ADagentError(RuntimeError):
    """可安全写入运行记录的项目异常。"""

    def __init__(self, code: str, message: str, *, location: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.location = location


class ConfigError(ADagentError):
    pass


class InputError(ADagentError):
    pass


class ToolError(ADagentError):
    pass


class ModelError(ADagentError):
    pass
