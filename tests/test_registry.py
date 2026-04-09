"""Tests for ToolRegistry."""

from __future__ import annotations

import pytest

from agent.tools import ToolSpec, ToolOutput
from agent.tools.registry import ToolRegistry

from conftest import FakeTool


class TestToolRegistry:
    def test_register_and_get(self):
        r = ToolRegistry()
        tool = FakeTool("bash", read_only=False)
        r.register(tool)
        assert r.get("bash") is tool

    def test_get_unknown_returns_none(self):
        r = ToolRegistry()
        assert r.get("nonexistent") is None

    def test_contains(self):
        r = ToolRegistry()
        r.register(FakeTool("bash", read_only=False))
        assert "bash" in r
        assert "unknown" not in r

    def test_len(self):
        r = ToolRegistry()
        assert len(r) == 0
        r.register(FakeTool("a", read_only=True))
        r.register(FakeTool("b", read_only=False))
        assert len(r) == 2

    def test_get_specs(self):
        r = ToolRegistry()
        r.register(FakeTool("bash", read_only=False))
        r.register(FakeTool("read_file", read_only=True))
        specs = r.get_specs()
        assert len(specs) == 2
        names = {s.name for s in specs}
        assert names == {"bash", "read_file"}

    def test_get_api_tools(self):
        r = ToolRegistry()
        r.register(FakeTool("bash", read_only=False))
        api_tools = r.get_api_tools()
        assert len(api_tools) == 1
        assert api_tools[0]["name"] == "bash"
        assert "description" in api_tools[0]
        assert "input_schema" in api_tools[0]

    def test_is_read_only(self):
        r = ToolRegistry()
        r.register(FakeTool("read_file", read_only=True))
        r.register(FakeTool("bash", read_only=False))
        assert r.is_read_only("read_file") is True
        assert r.is_read_only("bash") is False

    def test_is_read_only_unknown_defaults_false(self):
        r = ToolRegistry()
        assert r.is_read_only("nonexistent") is False

    def test_overwrite_registration(self):
        """Registering a tool with the same name overwrites."""
        r = ToolRegistry()
        t1 = FakeTool("bash", read_only=False, output="v1")
        t2 = FakeTool("bash", read_only=False, output="v2")
        r.register(t1)
        r.register(t2)
        assert r.get("bash") is t2
        assert len(r) == 1
