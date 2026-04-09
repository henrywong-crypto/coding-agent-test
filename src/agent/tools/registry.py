"""Tool registry — register, look up, and list tools."""

from __future__ import annotations

from typing import Any

from agent.tools import Tool, ToolOutput, ToolSpec


class ToolRegistry:
    """Central registry of available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def get_specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def get_api_tools(self) -> list[dict[str, Any]]:
        return [s.to_api_dict() for s in self.get_specs()]

    def is_read_only(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool.is_read_only if tool else False

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
