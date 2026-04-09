"""Tests for core coding tools: bash, read, write, edit, glob, grep."""

from __future__ import annotations

import os

import pytest

from agent.tools.bash import BashTool
from agent.tools.edit import EditTool
from agent.tools.glob_tool import GlobTool
from agent.tools.grep import GrepTool
from agent.tools.read import ReadTool
from agent.tools.write import WriteTool


@pytest.fixture(autouse=True)
def _clear_file_state():
    """Clear file state tracking between tests."""
    from agent.tools import file_state
    file_state.clear()
    yield
    file_state.clear()


# ---------------------------------------------------------------------------
# Bash
# ---------------------------------------------------------------------------


class TestBashTool:
    @pytest.fixture
    def tool(self):
        return BashTool()

    @pytest.mark.asyncio
    async def test_echo(self, tool):
        r = await tool.execute({"command": "echo hello"})
        assert not r.is_error
        assert "hello" in r.content

    @pytest.mark.asyncio
    async def test_exit_code(self, tool):
        r = await tool.execute({"command": "exit 1"})
        assert r.is_error
        assert "Exit code: 1" in r.content

    @pytest.mark.asyncio
    async def test_stderr_captured(self, tool):
        r = await tool.execute({"command": "echo err >&2"})
        # stderr merged into stdout
        assert "err" in r.content

    @pytest.mark.asyncio
    async def test_empty_command(self, tool):
        r = await tool.execute({"command": ""})
        assert r.is_error

    @pytest.mark.asyncio
    async def test_timeout(self, tool):
        r = await tool.execute({"command": "sleep 10", "timeout": 1})
        assert r.is_error
        assert "timed out" in r.content.lower()

    @pytest.mark.asyncio
    async def test_multiline_output(self, tool):
        r = await tool.execute({"command": "echo line1; echo line2; echo line3"})
        assert not r.is_error
        assert "line1" in r.content
        assert "line3" in r.content

    def test_not_read_only(self, tool):
        assert not tool.is_read_only

    def test_spec(self, tool):
        assert tool.spec.name == "bash"


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


class TestReadTool:
    @pytest.fixture
    def tool(self):
        return ReadTool()

    @pytest.mark.asyncio
    async def test_read_file(self, tool, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("line1\nline2\nline3\n")
        r = await tool.execute({"file_path": str(f)})
        assert not r.is_error
        assert "1\tline1" in r.content
        assert "3\tline3" in r.content

    @pytest.mark.asyncio
    async def test_read_missing(self, tool):
        r = await tool.execute({"file_path": "/nonexistent/file.txt"})
        assert r.is_error
        assert "not found" in r.content

    @pytest.mark.asyncio
    async def test_read_directory(self, tool, tmp_path):
        r = await tool.execute({"file_path": str(tmp_path)})
        assert r.is_error
        assert "directory" in r.content.lower()

    @pytest.mark.asyncio
    async def test_offset_and_limit(self, tool, tmp_path):
        f = tmp_path / "big.txt"
        f.write_text("\n".join(f"line{i}" for i in range(100)))
        r = await tool.execute({"file_path": str(f), "offset": 10, "limit": 5})
        assert not r.is_error
        assert "11\tline10" in r.content
        assert "15\tline14" in r.content
        assert "more lines" in r.content

    @pytest.mark.asyncio
    async def test_empty_file(self, tool, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        r = await tool.execute({"file_path": str(f)})
        assert "empty" in r.content.lower()

    @pytest.mark.asyncio
    async def test_binary_file(self, tool, tmp_path):
        f = tmp_path / "bin.dat"
        f.write_bytes(b"\x00\x01\x02\x03")
        r = await tool.execute({"file_path": str(f)})
        assert "Binary" in r.content

    def test_is_read_only(self, tool):
        assert tool.is_read_only


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


class TestWriteTool:
    @pytest.fixture
    def tool(self):
        return WriteTool()

    @pytest.mark.asyncio
    async def test_create_file(self, tool, tmp_path):
        f = tmp_path / "new.txt"
        r = await tool.execute({"file_path": str(f), "content": "hello\nworld\n"})
        assert not r.is_error
        assert "created successfully" in r.content.lower()
        assert f.read_text() == "hello\nworld\n"

    @pytest.mark.asyncio
    async def test_overwrite_file(self, tool, tmp_path):
        f = tmp_path / "exist.txt"
        f.write_text("old")
        # Must read before overwriting (staleness check)
        read_tool = ReadTool()
        await read_tool.execute({"file_path": str(f)})
        r = await tool.execute({"file_path": str(f), "content": "new"})
        assert not r.is_error
        assert "updated successfully" in r.content.lower()
        assert f.read_text() == "new"

    @pytest.mark.asyncio
    async def test_creates_parent_dirs(self, tool, tmp_path):
        f = tmp_path / "a" / "b" / "c.txt"
        r = await tool.execute({"file_path": str(f), "content": "deep"})
        assert not r.is_error
        assert f.read_text() == "deep"

    @pytest.mark.asyncio
    async def test_missing_path(self, tool):
        r = await tool.execute({"file_path": "", "content": "x"})
        assert r.is_error

    def test_not_read_only(self, tool):
        assert not tool.is_read_only


# ---------------------------------------------------------------------------
# Edit
# ---------------------------------------------------------------------------


class TestEditTool:
    @pytest.fixture
    def tool(self):
        return EditTool()

    @pytest.mark.asyncio
    async def test_simple_replace(self, tool, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("def foo():\n    return 1\n")
        # Read first (required by staleness check)
        read_tool = ReadTool()
        await read_tool.execute({"file_path": str(f)})
        r = await tool.execute({
            "file_path": str(f),
            "old_string": "return 1",
            "new_string": "return 42",
        })
        assert not r.is_error
        assert "updated successfully" in r.content.lower()
        assert "return 42" in f.read_text()

    @pytest.mark.asyncio
    async def test_not_found(self, tool, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("hello world\n")
        read_tool = ReadTool()
        await read_tool.execute({"file_path": str(f)})
        r = await tool.execute({
            "file_path": str(f),
            "old_string": "nonexistent",
            "new_string": "x",
        })
        assert r.is_error
        assert "not found" in r.content

    @pytest.mark.asyncio
    async def test_ambiguous_match(self, tool, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("x = 1\ny = 1\nz = 1\n")
        read_tool = ReadTool()
        await read_tool.execute({"file_path": str(f)})
        r = await tool.execute({
            "file_path": str(f),
            "old_string": "= 1",
            "new_string": "= 2",
        })
        assert r.is_error
        assert "3 matches" in r.content

    @pytest.mark.asyncio
    async def test_replace_all(self, tool, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("x = 1\ny = 1\nz = 1\n")
        read_tool = ReadTool()
        await read_tool.execute({"file_path": str(f)})
        r = await tool.execute({
            "file_path": str(f),
            "old_string": "= 1",
            "new_string": "= 2",
            "replace_all": True,
        })
        assert not r.is_error
        assert "all occurrences" in r.content.lower()
        assert f.read_text() == "x = 2\ny = 2\nz = 2\n"

    @pytest.mark.asyncio
    async def test_missing_file(self, tool, tmp_path):
        r = await tool.execute({
            "file_path": str(tmp_path / "nope.py"),
            "old_string": "a",
            "new_string": "b",
        })
        assert r.is_error

    @pytest.mark.asyncio
    async def test_identical_strings(self, tool, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("hello\n")
        r = await tool.execute({
            "file_path": str(f),
            "old_string": "hello",
            "new_string": "hello",
        })
        assert r.is_error
        assert "No changes to make" in r.content

    def test_not_read_only(self, tool):
        assert not tool.is_read_only


# ---------------------------------------------------------------------------
# Glob
# ---------------------------------------------------------------------------


class TestGlobTool:
    @pytest.fixture
    def tool(self):
        return GlobTool()

    @pytest.mark.asyncio
    async def test_find_py_files(self, tool, tmp_path):
        (tmp_path / "a.py").write_text("x")
        (tmp_path / "b.py").write_text("x")
        (tmp_path / "c.txt").write_text("x")
        r = await tool.execute({"pattern": "*.py", "path": str(tmp_path)})
        assert not r.is_error
        assert "a.py" in r.content
        assert "b.py" in r.content
        assert "c.txt" not in r.content

    @pytest.mark.asyncio
    async def test_recursive(self, tool, tmp_path):
        sub = tmp_path / "src" / "pkg"
        sub.mkdir(parents=True)
        (sub / "mod.py").write_text("x")
        r = await tool.execute({"pattern": "**/*.py", "path": str(tmp_path)})
        assert not r.is_error
        assert "mod.py" in r.content

    @pytest.mark.asyncio
    async def test_no_matches(self, tool, tmp_path):
        r = await tool.execute({"pattern": "*.xyz", "path": str(tmp_path)})
        assert "No files found" in r.content

    @pytest.mark.asyncio
    async def test_missing_dir(self, tool):
        r = await tool.execute({"pattern": "*.py", "path": "/nonexistent"})
        assert r.is_error

    def test_is_read_only(self, tool):
        assert tool.is_read_only


# ---------------------------------------------------------------------------
# Grep
# ---------------------------------------------------------------------------


class TestGrepTool:
    @pytest.fixture
    def tool(self):
        return GrepTool()

    @pytest.mark.asyncio
    async def test_find_pattern(self, tool, tmp_path):
        (tmp_path / "code.py").write_text("def hello():\n    pass\n")
        r = await tool.execute({"pattern": "def hello", "path": str(tmp_path), "output_mode": "content"})
        assert not r.is_error
        assert "hello" in r.content

    @pytest.mark.asyncio
    async def test_no_matches(self, tool, tmp_path):
        (tmp_path / "code.py").write_text("nothing here\n")
        r = await tool.execute({"pattern": "xyz_nonexistent", "path": str(tmp_path)})
        assert "No matches" in r.content

    @pytest.mark.asyncio
    async def test_case_insensitive(self, tool, tmp_path):
        (tmp_path / "test.txt").write_text("Hello World\n")
        r = await tool.execute({
            "pattern": "hello",
            "path": str(tmp_path),
            "case_insensitive": True,
            "output_mode": "content",
        })
        assert "Hello" in r.content or "hello" in r.content.lower()

    @pytest.mark.asyncio
    async def test_missing_path(self, tool):
        r = await tool.execute({"pattern": "x", "path": "/nonexistent"})
        assert r.is_error

    @pytest.mark.asyncio
    async def test_invalid_regex(self, tool, tmp_path):
        (tmp_path / "f.txt").write_text("x")
        # This only fails in Python fallback, rg handles it differently
        r = await tool.execute({"pattern": "[invalid", "path": str(tmp_path)})
        # Either works or returns error — both acceptable
        assert r.content  # Just ensure it doesn't crash

    @pytest.mark.asyncio
    async def test_files_only(self, tool, tmp_path):
        (tmp_path / "match.py").write_text("target string\n")
        (tmp_path / "other.py").write_text("nothing\n")
        r = await tool.execute({
            "pattern": "target",
            "path": str(tmp_path),
            "files_only": True,
        })
        assert "match.py" in r.content

    def test_is_read_only(self, tool):
        assert tool.is_read_only


# ---------------------------------------------------------------------------
# Integration: all tools in registry
# ---------------------------------------------------------------------------


class TestToolRegistry:
    def test_all_tools_register(self):
        from agent.tools.lua_edit import LuaEditTool
        from agent.tools.registry import ToolRegistry

        r = ToolRegistry()
        r.register(BashTool())
        r.register(ReadTool())
        r.register(WriteTool())
        r.register(EditTool())
        r.register(GlobTool())
        r.register(GrepTool())
        r.register(LuaEditTool())
        assert len(r) == 7

    def test_api_schemas_valid(self):
        from agent.tools.registry import ToolRegistry

        r = ToolRegistry()
        r.register(BashTool())
        r.register(ReadTool())
        schemas = r.get_api_tools()
        for s in schemas:
            assert "name" in s
            assert "description" in s
            assert "input_schema" in s

    def test_read_only_classification(self):
        from agent.tools.registry import ToolRegistry

        r = ToolRegistry()
        r.register(BashTool())
        r.register(ReadTool())
        r.register(GlobTool())
        r.register(GrepTool())
        r.register(WriteTool())
        r.register(EditTool())

        assert r.is_read_only("read_file")
        assert r.is_read_only("glob")
        assert r.is_read_only("grep")
        assert not r.is_read_only("bash")
        assert not r.is_read_only("write_file")
        assert not r.is_read_only("edit_file")
