"""Tests for Lua hooks bridge.

Covers:
  - Hook loading and availability
  - Pass-through default hooks
  - State modification via hooks
  - should_stop override
  - on_error action selection
  - Hot-reload
  - Graceful handling when lupa is unavailable
  - Hook errors don't crash the agent
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from agent.lua_hooks import LuaHooks
from agent.state import AgentState


# ======================================================================
# LOADING & AVAILABILITY
# ======================================================================


class TestLoading:
    def test_load_default_hooks(self):
        hooks = LuaHooks(project_path="lua/hooks.lua")
        assert hooks.available is True

    def test_load_nonexistent_script(self):
        """Missing script → still available (Lua runtime created), just no functions loaded."""
        hooks = LuaHooks(project_path="/nonexistent/path.lua")
        assert hooks.available is True

    def test_no_script_path(self):
        """No script → runtime available but no hook functions."""
        hooks = LuaHooks()
        assert hooks.available is True

    def test_inline_script(self):
        """Load hooks from a temp file."""
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("function should_stop(state) return true end\n")
            f.flush()
            hooks = LuaHooks(project_path=f.name)
            assert hooks.available is True
            assert hooks.should_stop(AgentState()) is True


# ======================================================================
# DEFAULT HOOKS (pass-through behavior)
# ======================================================================


class TestDefaultHooks:
    """Default lua/hooks.lua should not modify state or stop the loop."""

    @pytest.fixture
    def hooks(self):
        return LuaHooks(project_path="lua/hooks.lua")

    def test_on_before_model_passthrough(self, hooks):
        state = AgentState(system_prompt="test", turn=5, max_turns=50)
        result = hooks.on_before_model(state)
        assert result.turn == 5
        assert result.max_turns == 50

    def test_on_after_model_passthrough(self, hooks):
        state = AgentState(system_prompt="test")
        result = hooks.on_after_model(state, {"role": "assistant", "content": []})
        assert result.system_prompt == "test"  # Fields unchanged

    def test_should_stop_returns_false(self, hooks):
        state = AgentState(system_prompt="test")
        assert hooks.should_stop(state) is False

    def test_on_error_returns_abort(self, hooks):
        state = AgentState(system_prompt="test")
        assert hooks.on_error(state, Exception("test")) == "abort"

    def test_on_before_tools_passthrough(self, hooks):
        from agent.events import ToolCallStart

        state = AgentState()
        calls = [ToolCallStart("tc1", "bash", {})]
        result = hooks.on_before_tools(state, calls)
        assert result == calls

    def test_on_after_tools_passthrough(self, hooks):
        state = AgentState(system_prompt="test", turn=3)
        result = hooks.on_after_tools(state, [])
        assert result.turn == 3


# ======================================================================
# STATE MODIFICATION VIA HOOKS
# ======================================================================


class TestStateModification:
    """Lua hooks can modify state fields."""

    def test_modify_max_turns(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    state.max_turns = 200
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test", max_turns=100)
        result = hooks.on_before_model(state)
        assert result.max_turns == 200

    def test_modify_max_tokens(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    state.max_tokens = 32768
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test", max_tokens=16384)
        result = hooks.on_before_model(state)
        assert result.max_tokens == 32768

    def test_modify_model(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    state.model = "claude-opus-4-20250514"
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test")
        result = hooks.on_before_model(state)
        assert result.model == "claude-opus-4-20250514"

    def test_set_interrupted(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_after_tools(state, results)
    state.interrupted = true
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test")
        result = hooks.on_after_tools(state, [])
        assert result.interrupted is True


# ======================================================================
# SHOULD_STOP OVERRIDE
# ======================================================================


class TestShouldStop:
    """should_stop hook can force the loop to terminate."""

    def test_stop_after_n_turns(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function should_stop(state)
    return state.turn >= 3
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test", turn=2)
        assert hooks.should_stop(state) is False

        state.turn = 3
        assert hooks.should_stop(state) is True

    def test_stop_on_token_budget(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function should_stop(state)
    return state.total_input_tokens > 50000
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test", total_input_tokens=40000)
        assert hooks.should_stop(state) is False

        state.total_input_tokens = 60000
        assert hooks.should_stop(state) is True


# ======================================================================
# ON_ERROR ACTION
# ======================================================================


class TestOnError:
    def test_retry_action(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_error(state, error_msg)
    return "retry"
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState()
        assert hooks.on_error(state, Exception("err")) == "retry"

    def test_skip_action(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_error(state, error_msg)
    return "skip"
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState()
        assert hooks.on_error(state, Exception("err")) == "skip"

    def test_invalid_action_defaults_to_abort(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_error(state, error_msg)
    return "invalid_action"
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState()
        assert hooks.on_error(state, Exception("err")) == "abort"

    def test_nil_return_defaults_to_abort(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_error(state, error_msg)
    return nil
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState()
        assert hooks.on_error(state, Exception("err")) == "abort"


# ======================================================================
# HOT RELOAD
# ======================================================================


class TestHotReload:
    def test_reload_changes_behavior(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("function should_stop(state) return false end\n")
            f.flush()
            hooks = LuaHooks(project_path=f.name)
            assert hooks.should_stop(AgentState()) is False

            # Rewrite the file
            f.seek(0)
            f.truncate()
            f.write("function should_stop(state) return true end\n")
            f.flush()

            hooks.reload(f.name)
            assert hooks.should_stop(AgentState()) is True


# ======================================================================
# ERROR RESILIENCE
# ======================================================================


class TestErrorResilience:
    """Lua hook errors should not crash the agent."""

    def test_lua_error_returns_none(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    error("intentional lua error")
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(system_prompt="test", max_turns=50)
        # Should not raise, should return state unmodified
        result = hooks.on_before_model(state)
        assert result.max_turns == 50

    def test_should_stop_error_returns_false(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function should_stop(state)
    error("boom")
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        assert hooks.should_stop(AgentState()) is False

    def test_missing_hook_function(self):
        """Calling a hook that's not defined → no-op."""
        hooks = LuaHooks()  # No script loaded
        state = AgentState(system_prompt="test")
        result = hooks.on_before_model(state)
        assert result.max_turns == state.max_turns


# ======================================================================
# STATE SERIALIZATION ROUNDTRIP
# ======================================================================


class TestStateSerialization:
    """Verify state fields survive the Python → Lua → Python roundtrip."""

    def test_all_fields_visible_to_lua(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    -- Verify all expected fields exist
    assert(state.turn ~= nil)
    assert(state.max_turns ~= nil)
    assert(state.model ~= nil)
    assert(state.max_tokens ~= nil)
    assert(state.total_input_tokens ~= nil)
    assert(state.total_output_tokens ~= nil)
    assert(state.interrupted ~= nil)
    assert(state.message_count ~= nil)
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        state = AgentState(
            system_prompt="test",
            turn=5,
            max_turns=100,
            model="claude-sonnet-4-20250514",
            max_tokens=8192,
            total_input_tokens=1000,
            total_output_tokens=500,
        )
        state.messages = [{"role": "user", "content": "hi"}] * 3

        # Should not raise (Lua assertions pass)
        result = hooks.on_before_model(state)
        assert result.turn == 5
        assert result.max_tokens == 8192
