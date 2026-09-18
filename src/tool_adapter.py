"""Compatibility import for the dynamic ten-tool adapter."""

from src.dynamic_tool_adapter import DynamicToolAdapter

WorkbenchToolAdapter = DynamicToolAdapter

__all__ = ["DynamicToolAdapter", "WorkbenchToolAdapter"]
