"""Tests for Lua hooks integrated with the agent loop.

Verifies that hooks actually affect loop behavior:
  - should_stop forces early termination
  - on_before_model modifies state before API call
  - on_error with retry causes re-attempt
  - on_after_tools can set interrupted
"""

from __future__ import annotations

import tempfile

import pytest

from agent.events import AgentDone, ModelStart, ToolCallStart, ToolResult, TurnComplete
from agent.lua_hooks import LuaHooks
from agent.state import AgentState
from agent.tools.registry import ToolRegistry

from conftest import (
    FakeTool,
    MockClient,
    collect_events,
    events_of_type,
    make_text_events,
    make_tool_and_text_events,
)


class TestShouldStopInLoop:
    """should_stop hook terminates the loop even when tools are pending."""

    async def test_should_stop_after_first_tool_turn(self):
        """Hook forces stop after first tool execution → no second model call."""
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function should_stop(state)
    return state.turn >= 1
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        client = MockClient()
        state = AgentState(system_prompt="test")
        registry = ToolRegistry()
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        # Model would call tool, but should_stop should prevent loop continuation
        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {}, text="Running")
        )
        client.messages.add_response(make_text_events("Should not reach here"))

        events = await collect_events("Go", state, registry, client, hooks=hooks)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"

        # Only 1 model call, not 2
        model_starts = events_of_type(events, ModelStart)
        assert len(model_starts) == 1

        # Tool should NOT have been executed (should_stop is checked before tools)
        assert tool.call_count == 0


class TestOnBeforeModelInLoop:
    """on_before_model can modify state before API call."""

    async def test_hook_changes_model(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_before_model(state)
    state.model = "claude-opus-4-20250514"
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        client = MockClient()
        state = AgentState(system_prompt="test", model="claude-sonnet-4-20250514")
        registry = ToolRegistry()
        client.messages.add_response(make_text_events("ok"))

        await collect_events("Go", state, registry, client, hooks=hooks)

        # API call should use the hook-modified model
        assert client.messages.call_args_list[0]["model"] == "claude-opus-4-20250514"


class TestOnErrorRetryInLoop:
    """on_error returning 'retry' causes the loop to retry the model call."""

    async def test_retry_on_api_error(self):
        """Lua on_error returns 'retry' → turn is retried."""
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
local retry_count = 0
function on_error(state, error_msg)
    retry_count = retry_count + 1
    if retry_count <= 1 then
        return "retry"
    end
    return "abort"
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        client = MockClient()
        state = AgentState(system_prompt="test")
        registry = ToolRegistry()

        # First call fails, retry succeeds
        call_count = 0

        async def mock_stream(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                import anthropic
                from unittest.mock import MagicMock

                raise anthropic.APIStatusError(
                    message="overloaded",
                    response=MagicMock(status_code=529),
                    body={"error": {"message": "overloaded"}},
                )
            # Second call succeeds
            from agent.model import ModelResponse
            from agent.events import TextDelta

            yield TextDelta(text="Recovered!")
            yield ModelResponse(
                content_blocks=[{"type": "text", "text": "Recovered!"}],
                tool_calls=[],
                stop_reason="end_turn",
                input_tokens=50,
                output_tokens=20,
            )

        import agent.loop as loop_mod

        original = loop_mod.stream_model
        loop_mod.stream_model = mock_stream
        try:
            events = await collect_events("Go", state, registry, client, hooks=hooks)
        finally:
            loop_mod.stream_model = original

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        assert done[0].final_text == "Recovered!"
        assert call_count == 2


class TestOnAfterToolsInterrupt:
    """on_after_tools can set interrupted to stop the loop."""

    async def test_interrupt_after_tools(self):
        with tempfile.NamedTemporaryFile(suffix=".lua", mode="w", delete=False) as f:
            f.write("""
function on_after_tools(state, results)
    state.interrupted = true
    return state
end
""")
            f.flush()
            hooks = LuaHooks(project_path=f.name)

        client = MockClient()
        state = AgentState(system_prompt="test")
        registry = ToolRegistry()
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {})
        )
        client.messages.add_response(make_text_events("Should not reach"))

        events = await collect_events("Go", state, registry, client, hooks=hooks)

        # Tool was executed
        assert tool.call_count == 1

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "interrupted"

        # Only 1 model call
        model_starts = events_of_type(events, ModelStart)
        assert len(model_starts) == 1


class TestNoHooks:
    """Loop works fine without hooks (hooks=None)."""

    async def test_loop_without_hooks(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        registry = ToolRegistry()
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {})
        )
        client.messages.add_response(make_text_events("Done"))

        events = await collect_events("Go", state, registry, client, hooks=None)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        assert tool.call_count == 1
