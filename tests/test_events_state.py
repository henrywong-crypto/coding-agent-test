"""Tests for events and state dataclasses."""

from __future__ import annotations

import pytest

from agent.events import (
    AgentDone,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolProgress,
    ToolResult,
    TurnComplete,
)
from agent.state import AgentState


class TestEvents:
    """Event dataclass correctness."""

    def test_model_start(self):
        e = ModelStart(turn=1)
        assert e.turn == 1

    def test_text_delta(self):
        e = TextDelta(text="hello")
        assert e.text == "hello"

    def test_thinking_delta(self):
        e = ThinkingDelta(text="hmm")
        assert e.text == "hmm"

    def test_tool_call_start(self):
        e = ToolCallStart(tool_use_id="tc1", name="bash", input={"cmd": "ls"})
        assert e.tool_use_id == "tc1"
        assert e.name == "bash"
        assert e.input == {"cmd": "ls"}

    def test_tool_result_defaults(self):
        e = ToolResult(tool_use_id="tc1", name="bash", output="ok")
        assert e.is_error is False

    def test_tool_result_error(self):
        e = ToolResult(tool_use_id="tc1", name="bash", output="fail", is_error=True)
        assert e.is_error is True

    def test_tool_progress(self):
        e = ToolProgress(tool_use_id="tc1", data="50%")
        assert e.data == "50%"

    def test_turn_complete(self):
        e = TurnComplete(turn=3, has_tool_calls=True)
        assert e.turn == 3
        assert e.has_tool_calls is True

    def test_agent_done_completed(self):
        e = AgentDone(reason="completed", final_text="Done!")
        assert e.reason == "completed"
        assert e.final_text == "Done!"

    def test_agent_done_no_text(self):
        e = AgentDone(reason="max_turns")
        assert e.final_text is None

    def test_slots_prevent_arbitrary_attrs(self):
        """All events use __slots__ — no dynamic attrs allowed."""
        e = ModelStart(turn=1)
        with pytest.raises(AttributeError):
            e.nonexistent = True  # type: ignore


class TestAgentState:
    """AgentState dataclass correctness."""

    def test_defaults(self):
        s = AgentState()
        assert s.messages == []
        assert s.system_prompt == ""
        assert s.model == "claude-sonnet-4-20250514"
        assert s.max_turns == 100
        assert s.turn == 0
        assert s.max_tokens == 16_384
        assert s.total_input_tokens == 0
        assert s.total_output_tokens == 0
        assert s.interrupted is False
        assert s.transition is None
        assert s.max_output_retries == 0
        assert s.max_output_tokens_override is None

    def test_custom_values(self):
        s = AgentState(
            system_prompt="You are an agent.",
            model="claude-opus-4-20250514",
            max_turns=50,
            max_tokens=8192,
        )
        assert s.system_prompt == "You are an agent."
        assert s.model == "claude-opus-4-20250514"

    def test_messages_are_mutable(self):
        s = AgentState()
        s.messages.append({"role": "user", "content": "hi"})
        assert len(s.messages) == 1

    def test_independent_message_lists(self):
        s1 = AgentState()
        s2 = AgentState()
        s1.messages.append({"role": "user", "content": "hi"})
        assert len(s2.messages) == 0

    def test_next_creates_new_instance(self):
        s1 = AgentState(system_prompt="test", turn=1)
        s2 = s1.next(turn=2)
        assert s1.turn == 1
        assert s2.turn == 2
        assert s1 is not s2

    def test_next_copies_messages(self):
        s1 = AgentState(messages=[{"role": "user", "content": "hi"}])
        s2 = s1.next()
        s2.messages.append({"role": "assistant", "content": "hello"})
        assert len(s1.messages) == 1  # original untouched
        assert len(s2.messages) == 2

    def test_next_turn_reset(self):
        from agent.state import Transition
        s = AgentState(
            max_output_retries=3,
            max_output_tokens_override=65536,
            has_attempted_compact=True,
            api_retry_count=2,
        )
        s2 = s.next_turn_reset()
        assert s2.max_output_retries == 0
        assert s2.max_output_tokens_override is None
        assert s2.has_attempted_compact is False
        assert s2.api_retry_count == 0
        assert s2.transition.reason == "next_turn"

    def test_effective_max_tokens(self):
        s = AgentState(max_tokens=16384)
        assert s.effective_max_tokens == 16384

        s2 = s.next(max_output_tokens_override=65536)
        assert s2.effective_max_tokens == 65536
