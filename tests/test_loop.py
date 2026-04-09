"""Tests for the core agent loop.

Covers the main scenarios from Claude Code's query loop:
  - Single-turn text response (no tools)
  - Multi-turn tool calling
  - Max turns exhaustion
  - Interrupt handling
  - API error handling with Lua retry hook
  - Error recovery: max_output_tokens escalation + multi-turn recovery
  - Event sequence correctness
  - Message history construction
  - Token usage tracking
"""

from __future__ import annotations

import pytest

from agent.events import (
    AgentDone,
    ErrorRecovery,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolResult,
    TurnComplete,
)
from agent.loop import agent_loop
from agent.state import AgentState

from conftest import (
    FakeTool,
    MockClient,
    collect_events,
    events_of_type,
    make_text_events,
    make_tool_and_text_events,
    make_thinking_events,
)


# ======================================================================
# 1. BASIC SINGLE-TURN: Model responds with text, no tools
# ======================================================================


class TestSingleTurnTextResponse:
    """Like Claude Code's simplest path: model returns text, needsFollowUp=false."""

    async def test_basic_text_response(self, client, state, registry):
        client.messages.add_response(make_text_events("Hello, world!"))
        events = await collect_events("Hi", state, registry, client)

        assert isinstance(events[0], ModelStart)
        assert events[0].turn == 1

        text_deltas = events_of_type(events, TextDelta)
        assert len(text_deltas) == 1
        assert text_deltas[0].text == "Hello, world!"

        turn_completes = events_of_type(events, TurnComplete)
        assert len(turn_completes) == 1
        assert turn_completes[0].has_tool_calls is False

        done = events_of_type(events, AgentDone)
        assert len(done) == 1
        assert done[0].reason == "completed"
        assert done[0].final_text == "Hello, world!"

    async def test_empty_text_response(self, client, state, registry):
        client.messages.add_response(make_text_events(""))
        events = await collect_events("Hi", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        assert done[0].final_text in (None, "")

    async def test_event_order_text_only(self, client, state, registry):
        client.messages.add_response(make_text_events("test"))
        events = await collect_events("Hi", state, registry, client)

        types = [type(e).__name__ for e in events]
        assert types == ["ModelStart", "TextDelta", "TurnComplete", "AgentDone"]

    async def test_thinking_and_text_response(self, client, state, registry):
        client.messages.add_response(
            make_thinking_events("Let me think...", "The answer is 42.")
        )
        events = await collect_events("What's the answer?", state, registry, client)

        thinking = events_of_type(events, ThinkingDelta)
        assert len(thinking) == 1
        assert thinking[0].text == "Let me think..."

        text = events_of_type(events, TextDelta)
        assert len(text) == 1
        assert text[0].text == "The answer is 42."

        done = events_of_type(events, AgentDone)
        assert done[0].final_text == "The answer is 42."


# ======================================================================
# 2. MESSAGE HISTORY — check API call args instead of state.messages
#    (state is immutable — original object is not modified)
# ======================================================================


class TestMessageHistory:
    async def test_user_message_in_api_call(self, client, state, registry):
        """Initial user message is sent to the API (may have cache_control)."""
        client.messages.add_response(make_text_events("ok"))
        await collect_events("Hello", state, registry, client)

        call_args = client.messages.call_args_list[0]
        last_msg = call_args["messages"][-1]
        assert last_msg["role"] == "user"
        # Content may be string or list (with cache_control markers)
        if isinstance(last_msg["content"], str):
            assert last_msg["content"] == "Hello"
        else:
            assert last_msg["content"][0]["text"] == "Hello"

    async def test_tool_results_sent_in_followup_call(self, client, state, registry):
        """After tool execution, tool results are in the next API call's messages."""
        read_tool = FakeTool("read_file", read_only=True, output="file contents")
        registry.register(read_tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "read_file", {"path": "test.py"})
        )
        client.messages.add_response(make_text_events("I read the file."))

        await collect_events("Read test.py", state, registry, client)

        # Second API call should have tool results
        assert client.messages.call_count == 2
        second_call_msgs = client.messages.call_args_list[1]["messages"]
        # Last message should be tool_result
        last_msg = second_call_msgs[-1]
        assert last_msg["role"] == "user"
        assert last_msg["content"][0]["type"] == "tool_result"
        assert last_msg["content"][0]["tool_use_id"] == "tc1"
        assert last_msg["content"][0]["content"] == "file contents"

    async def test_content_blocks_list_prompt(self, client, state, registry):
        """Prompt as content blocks list works (may have cache_control)."""
        client.messages.add_response(make_text_events("ok"))
        prompt = [{"type": "text", "text": "Hello"}]
        await collect_events(prompt, state, registry, client)

        call_args = client.messages.call_args_list[0]
        last_msg = call_args["messages"][-1]
        assert last_msg["role"] == "user"
        assert last_msg["content"][0]["text"] == "Hello"


# ======================================================================
# 3. TOOL CALLING — Single and multi-turn
# ======================================================================


class TestToolCalling:
    async def test_single_tool_call(self, client, state, registry):
        read_tool = FakeTool("read_file", read_only=True, output="contents of file")
        registry.register(read_tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "read_file", {"path": "x.py"})
        )
        client.messages.add_response(make_text_events("Done reading."))

        events = await collect_events("Read x.py", state, registry, client)

        tool_starts = events_of_type(events, ToolCallStart)
        assert len(tool_starts) == 1
        assert tool_starts[0].name == "read_file"

        tool_results = events_of_type(events, ToolResult)
        assert len(tool_results) == 1
        assert tool_results[0].output == "contents of file"
        assert tool_results[0].is_error is False

    async def test_tool_called_exactly_once(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="stdout output")
        registry.register(tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {"command": "ls"})
        )
        client.messages.add_response(make_text_events("Listed files."))
        await collect_events("Run ls", state, registry, client)

        assert tool.call_count == 1
        assert tool.call_args == [{"command": "ls"}]

    async def test_multi_turn_tool_calling(self, client, state, registry):
        """Model calls tools in 3 turns before final text response."""
        tool = FakeTool("read_file", read_only=True, output="data")
        registry.register(tool)

        for i in range(3):
            client.messages.add_response(
                make_tool_and_text_events(f"tc{i}", "read_file", {"path": f"f{i}.py"})
            )
        client.messages.add_response(make_text_events("All done."))

        events = await collect_events("Read three files", state, registry, client)

        assert tool.call_count == 3

        model_starts = events_of_type(events, ModelStart)
        assert len(model_starts) == 4
        # Verify turn numbers increment
        assert [ms.turn for ms in model_starts] == [1, 2, 3, 4]

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"

    async def test_unknown_tool_returns_error(self, client, state, registry):
        client.messages.add_response(
            make_tool_and_text_events("tc1", "nonexistent_tool", {})
        )
        client.messages.add_response(make_text_events("Sorry, that failed."))
        events = await collect_events("Do something", state, registry, client)

        results = events_of_type(events, ToolResult)
        assert len(results) == 1
        assert results[0].is_error is True
        assert "unknown tool" in results[0].output

    async def test_tool_execution_error(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, raises=RuntimeError("command failed"))
        registry.register(tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {"command": "bad"})
        )
        client.messages.add_response(make_text_events("Error occurred."))
        events = await collect_events("Run bad", state, registry, client)

        results = events_of_type(events, ToolResult)
        assert len(results) == 1
        assert results[0].is_error is True
        assert "command failed" in results[0].output

    async def test_tool_error_result_in_api_call(self, client, state, registry):
        """Tool error result has is_error in the next API call messages."""
        tool = FakeTool("bash", read_only=False, raises=ValueError("bad input"))
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        client.messages.add_response(make_text_events("ok"))
        await collect_events("Run", state, registry, client)

        second_call = client.messages.call_args_list[1]["messages"]
        tool_result_msg = second_call[-1]
        block = tool_result_msg["content"][0]
        assert block["is_error"] is True

    async def test_multiple_tools_same_turn(self, client, state, registry):
        read = FakeTool("read_file", read_only=True, output="file data")
        grep = FakeTool("grep", read_only=True, output="match found")
        registry.register(read)
        registry.register(grep)

        import json
        from conftest import FakeContentBlock, FakeDelta, FakeStreamEvent

        events_list = [*make_tool_and_text_events("tc1", "read_file", {"path": "a.py"})]
        second_tool = [
            FakeStreamEvent(
                type="content_block_start",
                index=2,
                content_block=FakeContentBlock(type="tool_use", id="tc2", name="grep"),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=2,
                delta=FakeDelta(type="input_json_delta", partial_json=json.dumps({"pattern": "def"})),
            ),
            FakeStreamEvent(type="content_block_stop", index=2),
        ]
        events_list = events_list[:-1] + second_tool + events_list[-1:]

        client.messages.add_response(events_list)
        client.messages.add_response(make_text_events("Found it."))

        events = await collect_events("Search", state, registry, client)

        tool_starts = events_of_type(events, ToolCallStart)
        assert len(tool_starts) == 2
        results = events_of_type(events, ToolResult)
        assert len(results) == 2
        assert read.call_count == 1
        assert grep.call_count == 1


# ======================================================================
# 4. MAX TURNS
# ======================================================================


class TestMaxTurns:
    async def test_max_turns_exhaustion(self, client, registry):
        state = AgentState(system_prompt="test", max_turns=3)
        tool = FakeTool("read_file", read_only=True, output="data")
        registry.register(tool)

        for _ in range(10):
            client.messages.add_response(
                make_tool_and_text_events("tc", "read_file", {})
            )
        events = await collect_events("Go", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "max_turns"
        model_starts = events_of_type(events, ModelStart)
        assert len(model_starts) == 3

    async def test_max_turns_1(self, client, registry):
        state = AgentState(system_prompt="test", max_turns=1)
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        events = await collect_events("Go", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "max_turns"

    async def test_completes_before_max_turns(self, client, registry):
        state = AgentState(system_prompt="test", max_turns=100)
        client.messages.add_response(make_text_events("Done immediately."))

        events = await collect_events("Go", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        model_starts = events_of_type(events, ModelStart)
        assert len(model_starts) == 1


# ======================================================================
# 5. INTERRUPT
# ======================================================================


class TestInterrupt:
    async def test_interrupt_stops_loop(self, client, registry):
        state = AgentState(system_prompt="test", max_turns=100, interrupted=True)
        events = await collect_events("Go", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "interrupted"

    async def test_interrupt_before_any_turn(self, client, registry):
        state = AgentState(system_prompt="test", interrupted=True)
        events = await collect_events("Go", state, registry, client)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "interrupted"


# ======================================================================
# 6. API ERROR HANDLING
# ======================================================================


class TestApiErrors:
    async def test_api_error_yields_error_done(self, client, state, registry):
        import anthropic
        from unittest.mock import MagicMock

        async def _raise_api_error(*args, **kwargs):
            raise anthropic.APIStatusError(
                message="bad request",
                response=MagicMock(status_code=400),
                body={"error": {"message": "bad request"}},
            )
            yield  # noqa: unreachable

        import agent.loop as loop_mod
        original = loop_mod.stream_model
        loop_mod.stream_model = _raise_api_error
        try:
            events = await collect_events("Go", state, registry, client)
        finally:
            loop_mod.stream_model = original

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "error"

    async def test_unexpected_error_yields_error_done(self, client, state, registry):
        async def _raise_error(*args, **kwargs):
            raise ConnectionError("network down")
            yield  # noqa: unreachable

        import agent.loop as loop_mod
        original = loop_mod.stream_model
        loop_mod.stream_model = _raise_error
        try:
            events = await collect_events("Go", state, registry, client)
        finally:
            loop_mod.stream_model = original

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "error"
        assert "network down" in done[0].final_text

    async def test_retryable_429_retries(self, client, state, registry):
        """429 errors are retried with backoff."""
        import anthropic
        from unittest.mock import MagicMock
        from agent.model import ModelResponse
        from agent.events import TextDelta

        call_count = 0

        async def _mock_stream(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise anthropic.APIStatusError(
                    message="rate limited",
                    response=MagicMock(status_code=429),
                    body={"error": {"message": "rate limited"}},
                )
            yield TextDelta(text="ok")
            yield ModelResponse(
                content_blocks=[{"type": "text", "text": "ok"}],
                stop_reason="end_turn",
                input_tokens=10, output_tokens=5,
            )

        import agent.loop as loop_mod
        original = loop_mod.stream_model
        loop_mod.stream_model = _mock_stream
        try:
            events = await collect_events("Go", state, registry, client)
        finally:
            loop_mod.stream_model = original

        recoveries = events_of_type(events, ErrorRecovery)
        assert len(recoveries) == 2
        assert all(r.error_type == "rate_limit" for r in recoveries)

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        assert call_count == 3


# ======================================================================
# 7. MAX OUTPUT TOKENS RECOVERY
# ======================================================================


class TestMaxOutputTokensRecovery:
    """Like Claude Code's max_output_tokens escalation + recovery loop."""

    async def test_escalation(self, client, state, registry):
        """First hit → escalate to 64k and retry."""
        from conftest import FakeStreamEvent, FakeMessage, FakeUsage, FakeDelta, FakeContentBlock

        # First response: max_tokens stop reason
        truncated_events = [
            FakeStreamEvent(type="message_start", message=FakeMessage()),
            FakeStreamEvent(type="content_block_start", index=0,
                            content_block=FakeContentBlock(type="text")),
            FakeStreamEvent(type="content_block_delta", index=0,
                            delta=FakeDelta(type="text_delta", text="truncated")),
            FakeStreamEvent(type="content_block_stop", index=0),
            FakeStreamEvent(type="message_delta",
                            delta=FakeDelta(type="message_delta", stop_reason="max_tokens"),
                            usage=FakeUsage(output_tokens=16384)),
        ]
        client.messages.add_response(truncated_events)

        # Second response: succeeds with end_turn
        client.messages.add_response(make_text_events("Complete response"))

        events = await collect_events("Go", state, registry, client)

        recoveries = events_of_type(events, ErrorRecovery)
        assert len(recoveries) == 1
        assert recoveries[0].action == "escalate"

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"
        assert done[0].final_text == "Complete response"

        # Second call should use escalated max_tokens
        assert client.messages.call_args_list[1]["max_tokens"] == 65536

    async def test_multi_turn_recovery(self, client, state, registry):
        """After escalation, if still truncated → multi-turn recovery."""
        from conftest import FakeStreamEvent, FakeMessage, FakeUsage, FakeDelta, FakeContentBlock

        def make_truncated():
            return [
                FakeStreamEvent(type="message_start", message=FakeMessage()),
                FakeStreamEvent(type="content_block_start", index=0,
                                content_block=FakeContentBlock(type="text")),
                FakeStreamEvent(type="content_block_delta", index=0,
                                delta=FakeDelta(type="text_delta", text="partial")),
                FakeStreamEvent(type="content_block_stop", index=0),
                FakeStreamEvent(type="message_delta",
                                delta=FakeDelta(type="message_delta", stop_reason="max_tokens"),
                                usage=FakeUsage(output_tokens=65536)),
            ]

        # 1st: truncated → escalate
        client.messages.add_response(make_truncated())
        # 2nd: still truncated (escalated) → recovery 1
        client.messages.add_response(make_truncated())
        # 3rd: still truncated → recovery 2
        client.messages.add_response(make_truncated())
        # 4th: still truncated → recovery 3
        client.messages.add_response(make_truncated())
        # 5th: should give up (exhausted 3 recoveries)
        # Actually after 3 recoveries it falls through to completed

        events = await collect_events("Go", state, registry, client)

        recoveries = events_of_type(events, ErrorRecovery)
        # 1 escalate + 3 recovery = 4
        assert len(recoveries) == 4
        assert recoveries[0].action == "escalate"
        assert recoveries[1].action == "recovery"
        assert recoveries[2].action == "recovery"
        assert recoveries[3].action == "recovery"

        done = events_of_type(events, AgentDone)
        assert done[0].reason == "completed"


# ======================================================================
# 8. TOKEN USAGE — verify via API call count (model no longer mutates state)
# ======================================================================


class TestTokenUsage:
    async def test_single_turn_api_called_once(self, client, state, registry):
        client.messages.add_response(make_text_events("Hello"))
        await collect_events("Hi", state, registry, client)
        assert client.messages.call_count == 1

    async def test_multi_turn_api_called_correctly(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        client.messages.add_response(make_text_events("Done"))
        await collect_events("Go", state, registry, client)

        assert client.messages.call_count == 2


# ======================================================================
# 9. TURN COUNTER — check via ModelStart events
# ======================================================================


class TestTurnCounter:
    async def test_turn_increments_per_model_call(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        client.messages.add_response(make_tool_and_text_events("tc2", "bash", {}))
        client.messages.add_response(make_text_events("Done"))
        events = await collect_events("Go", state, registry, client)

        starts = events_of_type(events, ModelStart)
        assert [s.turn for s in starts] == [1, 2, 3]

    async def test_model_start_events_have_correct_turn(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        client.messages.add_response(make_text_events("Done"))
        events = await collect_events("Go", state, registry, client)

        starts = events_of_type(events, ModelStart)
        assert [s.turn for s in starts] == [1, 2]


# ======================================================================
# 10. TOOL SPECS SENT TO API
# ======================================================================


class TestToolSpecsSentToApi:
    async def test_tools_passed_to_model(self, client, state, registry):
        tool = FakeTool("read_file", read_only=True, output="ok")
        registry.register(tool)

        client.messages.add_response(make_text_events("No tools needed."))
        await collect_events("Hi", state, registry, client)

        call_args = client.messages.call_args_list[0]
        assert "tools" in call_args
        assert len(call_args["tools"]) == 1
        assert call_args["tools"][0]["name"] == "read_file"

    async def test_no_tools_key_when_empty(self, client, state, registry):
        client.messages.add_response(make_text_events("ok"))
        await collect_events("Hi", state, registry, client)

        call_args = client.messages.call_args_list[0]
        assert call_args.get("tools") is None or call_args.get("tools") == []

    async def test_system_prompt_sent(self, client, state, registry):
        state = AgentState(system_prompt="You are a coding agent.")
        client.messages.add_response(make_text_events("ok"))
        await collect_events("Hi", state, registry, client)

        system = client.messages.call_args_list[0]["system"]
        # System prompt is now sent as blocks (with cache_control)
        if isinstance(system, str):
            assert system == "You are a coding agent."
        else:
            assert system[0]["text"] == "You are a coding agent."


# ======================================================================
# 11. EVENT SEQUENCE
# ======================================================================


class TestEventSequence:
    async def test_tool_cycle_event_sequence(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="output")
        registry.register(tool)

        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {"cmd": "ls"}, text="Running ls")
        )
        client.messages.add_response(make_text_events("Done."))
        events = await collect_events("Run ls", state, registry, client)

        types = [type(e).__name__ for e in events]
        assert types[0] == "ModelStart"
        assert "TextDelta" in types
        assert "ToolCallStart" in types
        assert "TurnComplete" in types
        assert "ToolResult" in types
        model_start_indices = [i for i, t in enumerate(types) if t == "ModelStart"]
        assert len(model_start_indices) == 2
        assert types[-1] == "AgentDone"

    async def test_no_tool_result_before_tool_execution(self, client, state, registry):
        tool = FakeTool("bash", read_only=False, output="ok")
        registry.register(tool)

        client.messages.add_response(make_tool_and_text_events("tc1", "bash", {}))
        client.messages.add_response(make_text_events("Done"))
        events = await collect_events("Go", state, registry, client)

        types = [type(e).__name__ for e in events]
        tc_idx = types.index("TurnComplete")
        tr_idx = types.index("ToolResult")
        assert tr_idx > tc_idx
