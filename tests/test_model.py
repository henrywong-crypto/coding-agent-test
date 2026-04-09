"""Tests for the streaming model client.

Verifies that stream_model correctly translates Anthropic streaming events
into our event types (TextDelta, ThinkingDelta, ToolCallStart) and
accumulates a ModelResponse.
"""

from __future__ import annotations

import json

import pytest

from agent.events import TextDelta, ThinkingDelta, ToolCallStart
from agent.model import ModelResponse, stream_model
from agent.state import AgentState
from agent.tools import ToolSpec

from conftest import (
    FakeContentBlock,
    FakeDelta,
    FakeMessage,
    FakeStreamEvent,
    FakeUsage,
    MockClient,
    make_text_events,
    make_thinking_events,
    make_tool_and_text_events,
)


async def _collect_stream(client, state, tool_specs=None):
    """Helper to collect all events from stream_model."""
    if tool_specs is None:
        tool_specs = []
    events = []
    async for event in stream_model(client, state, tool_specs):
        events.append(event)
    return events


class TestTextStreaming:
    """Verify text response streaming."""

    async def test_text_delta_yielded(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("Hello!"))

        events = await _collect_stream(client, state)

        text_deltas = [e for e in events if isinstance(e, TextDelta)]
        assert len(text_deltas) == 1
        assert text_deltas[0].text == "Hello!"

    async def test_model_response_is_last_event(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("Hello!"))

        events = await _collect_stream(client, state)

        assert isinstance(events[-1], ModelResponse)

    async def test_model_response_has_content_blocks(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("Hello!"))

        events = await _collect_stream(client, state)
        resp = events[-1]

        assert len(resp.content_blocks) == 1
        assert resp.content_blocks[0]["type"] == "text"
        assert resp.content_blocks[0]["text"] == "Hello!"

    async def test_multi_chunk_text(self):
        """Multiple text deltas accumulate into one content block."""
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]

        events_list = [
            FakeStreamEvent(
                type="message_start",
                message=FakeMessage(usage=FakeUsage(input_tokens=50)),
            ),
            FakeStreamEvent(
                type="content_block_start",
                index=0,
                content_block=FakeContentBlock(type="text"),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="text_delta", text="Hello "),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="text_delta", text="world!"),
            ),
            FakeStreamEvent(type="content_block_stop", index=0),
            FakeStreamEvent(
                type="message_delta",
                delta=FakeDelta(type="message_delta", stop_reason="end_turn"),
                usage=FakeUsage(output_tokens=10),
            ),
        ]
        client.messages.add_response(events_list)

        events = await _collect_stream(client, state)

        text_deltas = [e for e in events if isinstance(e, TextDelta)]
        assert len(text_deltas) == 2
        assert text_deltas[0].text == "Hello "
        assert text_deltas[1].text == "world!"

        resp = events[-1]
        assert resp.content_blocks[0]["text"] == "Hello world!"


class TestThinkingStreaming:
    """Verify thinking block streaming."""

    async def test_thinking_delta_yielded(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_thinking_events("hmm", "answer"))

        events = await _collect_stream(client, state)

        thinking = [e for e in events if isinstance(e, ThinkingDelta)]
        assert len(thinking) == 1
        assert thinking[0].text == "hmm"

    async def test_thinking_and_text_both_in_response(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_thinking_events("thinking...", "result"))

        events = await _collect_stream(client, state)

        resp = events[-1]
        assert len(resp.content_blocks) == 2
        assert resp.content_blocks[0]["type"] == "thinking"
        assert resp.content_blocks[1]["type"] == "text"


class TestToolUseStreaming:
    """Verify tool_use block streaming."""

    async def test_tool_call_start_yielded(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(
            make_tool_and_text_events("tc1", "read_file", {"path": "test.py"})
        )

        events = await _collect_stream(client, state)

        tool_calls = [e for e in events if isinstance(e, ToolCallStart)]
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_use_id == "tc1"
        assert tool_calls[0].name == "read_file"
        assert tool_calls[0].input == {"path": "test.py"}

    async def test_tool_call_in_model_response(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(
            make_tool_and_text_events("tc1", "bash", {"command": "ls"})
        )

        events = await _collect_stream(client, state)

        resp = events[-1]
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "bash"

    async def test_partial_json_accumulation(self):
        """JSON input arrives in multiple chunks."""
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]

        events_list = [
            FakeStreamEvent(
                type="message_start",
                message=FakeMessage(),
            ),
            FakeStreamEvent(
                type="content_block_start",
                index=0,
                content_block=FakeContentBlock(type="tool_use", id="tc1", name="bash"),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="input_json_delta", partial_json='{"com'),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="input_json_delta", partial_json='mand": "ls"}'),
            ),
            FakeStreamEvent(type="content_block_stop", index=0),
            FakeStreamEvent(
                type="message_delta",
                delta=FakeDelta(type="message_delta", stop_reason="tool_use"),
                usage=FakeUsage(output_tokens=20),
            ),
        ]
        client.messages.add_response(events_list)

        events = await _collect_stream(client, state)

        tool_calls = [e for e in events if isinstance(e, ToolCallStart)]
        assert tool_calls[0].input == {"command": "ls"}

    async def test_invalid_json_defaults_to_empty(self):
        """Invalid JSON in tool input → empty dict."""
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]

        events_list = [
            FakeStreamEvent(
                type="message_start",
                message=FakeMessage(),
            ),
            FakeStreamEvent(
                type="content_block_start",
                index=0,
                content_block=FakeContentBlock(type="tool_use", id="tc1", name="bash"),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="input_json_delta", partial_json="{invalid json"),
            ),
            FakeStreamEvent(type="content_block_stop", index=0),
            FakeStreamEvent(
                type="message_delta",
                delta=FakeDelta(type="message_delta", stop_reason="tool_use"),
                usage=FakeUsage(output_tokens=20),
            ),
        ]
        client.messages.add_response(events_list)

        events = await _collect_stream(client, state)

        tool_calls = [e for e in events if isinstance(e, ToolCallStart)]
        assert tool_calls[0].input == {}


class TestTokenTracking:
    """Verify token usage is returned in ModelResponse (state is NOT mutated)."""

    async def test_input_tokens_in_response(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        events = await _collect_stream(client, state)
        resp = events[-1]

        assert resp.input_tokens == 100
        # State is NOT mutated
        assert state.total_input_tokens == 0

    async def test_output_tokens_in_response(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        events = await _collect_stream(client, state)
        resp = events[-1]

        assert resp.output_tokens == 50
        assert state.total_output_tokens == 0

    async def test_tokens_returned_per_call(self):
        """Each call returns its own token counts."""
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]

        client.messages.add_response(make_text_events("first"))
        events1 = await _collect_stream(client, state)

        client.messages.add_response(make_text_events("second"))
        events2 = await _collect_stream(client, state)

        assert events1[-1].input_tokens == 100
        assert events2[-1].input_tokens == 100


class TestApiParams:
    """Verify correct parameters are sent to the API."""

    async def test_model_passed(self):
        client = MockClient()
        state = AgentState(system_prompt="test", model="claude-opus-4-20250514")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        await _collect_stream(client, state)

        assert client.messages.call_args_list[0]["model"] == "claude-opus-4-20250514"

    async def test_max_tokens_passed(self):
        client = MockClient()
        state = AgentState(system_prompt="test", max_tokens=4096)
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        await _collect_stream(client, state)

        assert client.messages.call_args_list[0]["max_tokens"] == 4096

    async def test_tools_passed_when_present(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        specs = [ToolSpec("bash", "Run commands", {"type": "object", "properties": {}})]
        await _collect_stream(client, state, tool_specs=specs)

        call_args = client.messages.call_args_list[0]
        assert "tools" in call_args
        assert call_args["tools"][0]["name"] == "bash"

    async def test_no_system_when_empty(self):
        client = MockClient()
        state = AgentState(system_prompt="")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        await _collect_stream(client, state)

        assert "system" not in client.messages.call_args_list[0]

    async def test_stop_reason_captured(self):
        client = MockClient()
        state = AgentState(system_prompt="test")
        state.messages = [{"role": "user", "content": "hi"}]
        client.messages.add_response(make_text_events("ok"))

        events = await _collect_stream(client, state)

        resp = events[-1]
        assert resp.stop_reason == "end_turn"
