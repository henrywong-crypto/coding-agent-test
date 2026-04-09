"""Tests for the Lua self-improvement mechanism.

Tests cover:
  - LuaEditTool: read, write, patch actions
  - on_turn_complete hook
  - Hot-reload after write
  - Backup creation
  - Lua syntax validation
"""

from __future__ import annotations

import pytest

from agent.tools.lua_edit import LuaEditTool


# ---------------------------------------------------------------------------
# LuaEditTool — read/write/patch
# ---------------------------------------------------------------------------


class TestLuaEditToolRead:
    @pytest.mark.asyncio
    async def test_read_existing(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        hooks_file.write_text("function on_before_model(state)\n    return state\nend\n")

        tool = LuaEditTool(hooks_path=hooks_file)
        result = await tool.execute({"action": "read"})

        assert not result.is_error
        assert "on_before_model" in result.content

    @pytest.mark.asyncio
    async def test_read_missing(self, tmp_path):
        tool = LuaEditTool(hooks_path=tmp_path / "nonexistent.lua")
        result = await tool.execute({"action": "read"})

        assert not result.is_error
        assert "No hooks file" in result.content


class TestLuaEditToolWrite:
    @pytest.mark.asyncio
    async def test_write_creates_file(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        tool = LuaEditTool(hooks_path=hooks_file)

        lua_content = "function on_before_model(state)\n    return state\nend\n"
        result = await tool.execute({"action": "write", "content": lua_content})

        assert not result.is_error
        assert hooks_file.exists()
        assert hooks_file.read_text() == lua_content

    @pytest.mark.asyncio
    async def test_write_rejects_bad_lua(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        tool = LuaEditTool(hooks_path=hooks_file)

        # Missing 'end' keyword
        bad_lua = "function broken()\n    -- no end\n"
        result = await tool.execute({"action": "write", "content": bad_lua})

        pytest.importorskip("lupa")
        assert result.is_error
        assert "syntax error" in result.content.lower() or "error" in result.content.lower()

    @pytest.mark.asyncio
    async def test_write_creates_backup(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        hooks_file.write_text("-- original\n")

        # Override backup dir to be within tmp_path
        import agent.tools.lua_edit as lua_edit_module
        original_backup_dir = lua_edit_module.BACKUP_DIR
        lua_edit_module.BACKUP_DIR = tmp_path / ".backups"

        try:
            tool = LuaEditTool(hooks_path=hooks_file)
            await tool.execute({"action": "write", "content": "-- updated\n"})

            backups = list((tmp_path / ".backups").glob("hooks_*.lua"))
            assert len(backups) == 1
            assert backups[0].read_text() == "-- original\n"
        finally:
            lua_edit_module.BACKUP_DIR = original_backup_dir

    @pytest.mark.asyncio
    async def test_write_missing_content(self, tmp_path):
        tool = LuaEditTool(hooks_path=tmp_path / "hooks.lua")
        result = await tool.execute({"action": "write"})
        assert result.is_error

    @pytest.mark.asyncio
    async def test_write_reloads_hooks(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        hooks_file.write_text("-- v1\n")

        class MockHooks:
            reloaded = False
            def reload(self, path):
                self.reloaded = True

        tool = LuaEditTool(hooks_path=hooks_file)
        tool._hooks_ref = MockHooks()

        await tool.execute({"action": "write", "content": "-- v2\n"})
        assert tool._hooks_ref.reloaded


class TestLuaEditToolPatch:
    @pytest.mark.asyncio
    async def test_patch_replaces_function(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        hooks_file.write_text(
            "function on_before_model(state)\n"
            "    return state\n"
            "end\n"
            "\n"
            "function should_stop(state)\n"
            "    return false\n"
            "end\n"
        )

        tool = LuaEditTool(hooks_path=hooks_file)
        new_fn = "function should_stop(state)\n    return state.turn > 10\nend"
        result = await tool.execute({
            "action": "patch",
            "function_name": "should_stop",
            "content": new_fn,
        })

        assert not result.is_error
        content = hooks_file.read_text()
        assert "state.turn > 10" in content
        assert "return false" not in content
        # Other function preserved
        assert "on_before_model" in content

    @pytest.mark.asyncio
    async def test_patch_nonexistent_function(self, tmp_path):
        hooks_file = tmp_path / "hooks.lua"
        hooks_file.write_text("function foo()\n    return nil\nend\n")

        tool = LuaEditTool(hooks_path=hooks_file)
        result = await tool.execute({
            "action": "patch",
            "function_name": "bar",
            "content": "function bar()\n    return true\nend",
        })

        assert result.is_error
        assert "not found" in result.content

    @pytest.mark.asyncio
    async def test_patch_no_file(self, tmp_path):
        tool = LuaEditTool(hooks_path=tmp_path / "missing.lua")
        result = await tool.execute({
            "action": "patch",
            "function_name": "foo",
            "content": "function foo()\nend",
        })
        assert result.is_error

    @pytest.mark.asyncio
    async def test_patch_missing_params(self, tmp_path):
        tool = LuaEditTool(hooks_path=tmp_path / "hooks.lua")
        result = await tool.execute({"action": "patch"})
        assert result.is_error


class TestLuaEditToolSpec:
    def test_spec_name(self):
        tool = LuaEditTool()
        assert tool.spec.name == "update_hooks"

    def test_not_read_only(self):
        tool = LuaEditTool()
        assert not tool.is_read_only

    @pytest.mark.asyncio
    async def test_unknown_action(self):
        tool = LuaEditTool()
        result = await tool.execute({"action": "delete"})
        assert result.is_error


# ---------------------------------------------------------------------------
# on_turn_complete hook integration
# ---------------------------------------------------------------------------


class TestOnTurnComplete:
    def test_hook_called_with_turn_info(self):
        """on_turn_complete is callable and returns None by default."""
        pytest.importorskip("lupa")
        from agent.lua_hooks import LuaHooks
        from agent.state import AgentState

        # Create hooks with the default lua file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write(
                "function on_turn_complete(state, turn_info)\n"
                "    return nil\n"
                "end\n"
            )
            f.flush()

            hooks = LuaHooks(global_path=f.name, project_path="/dev/null")
            state = AgentState(system_prompt="test")

            turn_info = {
                "turn": 1,
                "had_tool_calls": True,
                "tool_error_count": 0,
                "tool_names": "bash",
                "text_length": 100,
                "stop_reason": "end_turn",
            }
            result = hooks.on_turn_complete(state, turn_info)
            assert result is None

    def test_hook_returns_improvement_signal(self):
        """on_turn_complete can return improvement suggestions."""
        pytest.importorskip("lupa")
        from agent.lua_hooks import LuaHooks
        from agent.state import AgentState

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write(
                "function on_turn_complete(state, turn_info)\n"
                '    if turn_info.tool_error_count > 0 then\n'
                '        return { improve = true, reason = "tool errors", suggestion = "fix it" }\n'
                '    end\n'
                '    return nil\n'
                "end\n"
            )
            f.flush()

            hooks = LuaHooks(global_path=f.name, project_path="/dev/null")
            state = AgentState(system_prompt="test")

            # Turn with errors
            result = hooks.on_turn_complete(state, {
                "turn": 1,
                "had_tool_calls": True,
                "tool_error_count": 2,
                "tool_names": "bash",
                "text_length": 50,
                "stop_reason": "end_turn",
            })
            assert result is not None
            assert result["improve"] is True
            assert "tool errors" in str(result["reason"])

            # Turn without errors
            result = hooks.on_turn_complete(state, {
                "turn": 2,
                "had_tool_calls": True,
                "tool_error_count": 0,
                "tool_names": "bash",
                "text_length": 50,
                "stop_reason": "end_turn",
            })
            assert result is None

    def test_hook_without_lupa(self):
        """on_turn_complete degrades gracefully without lupa."""
        from agent.lua_hooks import LuaHooks
        from agent.state import AgentState

        hooks = LuaHooks(global_path="/dev/null", project_path="/dev/null")
        # Even if lupa isn't installed, it should not crash
        state = AgentState(system_prompt="test")
        result = hooks.on_turn_complete(state, {"turn": 1})
        assert result is None
