"""Tests for ChatPanel event rendering and text accumulation."""

from __future__ import annotations

import pytest

from agent.events import (
    AgentDone,
    ErrorRecovery,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolProgress,
    ToolResult,
    TurnComplete,
)
from agent.state import AgentState
from agent.ui.chat import MergedBlock, _event_to_renderable, merge_events
from agent.ui.messages import INDICATOR
from agent.ui.event_log import EventLog, EventRecord


def _make_records(*events) -> list[EventRecord]:
    """Helper: wrap events into EventRecords."""
    log = EventLog()
    state = AgentState(system_prompt="test", turn=1)
    for e in events:
        log.append(e, state)
    return log.all()


class TestMergeEvents:
    """Test that consecutive TextDeltas/ThinkingDeltas are merged."""

    def test_consecutive_text_deltas_merged(self):
        records = _make_records(
            TextDelta(text="Hello "),
            TextDelta(text="world"),
            TextDelta(text="!"),
        )
        blocks = merge_events(records)
        assert len(blocks) == 1
        assert blocks[0].kind == "text"
        assert blocks[0].data == "Hello world!"

    def test_consecutive_thinking_deltas_merged(self):
        records = _make_records(
            ThinkingDelta(text="Let me "),
            ThinkingDelta(text="think..."),
        )
        blocks = merge_events(records)
        assert len(blocks) == 1
        assert blocks[0].kind == "thinking"
        assert blocks[0].data == "Let me think..."

    def test_text_interrupted_by_tool(self):
        records = _make_records(
            TextDelta(text="Before "),
            TextDelta(text="tool"),
            ToolCallStart("id1", "bash", {"command": "ls"}),
            TextDelta(text="After tool"),
        )
        blocks = merge_events(records)
        assert len(blocks) == 3
        assert blocks[0].kind == "text"
        assert blocks[0].data == "Before tool"
        assert blocks[1].kind == "event"
        assert blocks[2].kind == "text"
        assert blocks[2].data == "After tool"

    def test_thinking_then_text(self):
        records = _make_records(
            ThinkingDelta(text="hmm"),
            TextDelta(text="answer"),
        )
        blocks = merge_events(records)
        assert len(blocks) == 2
        assert blocks[0].kind == "thinking"
        assert blocks[0].data == "hmm"
        assert blocks[1].kind == "text"
        assert blocks[1].data == "answer"

    def test_non_text_events_pass_through(self):
        records = _make_records(
            ModelStart(turn=1),
            ToolCallStart("id1", "bash", {"command": "ls"}),
            ToolResult("id1", "bash", "output"),
        )
        blocks = merge_events(records)
        assert len(blocks) == 3
        assert all(b.kind == "event" for b in blocks)

    def test_empty_records(self):
        assert merge_events([]) == []

    def test_block_ids_are_monotonic(self):
        records = _make_records(
            TextDelta(text="a"),
            TextDelta(text="b"),
            ToolCallStart("id1", "bash", {}),
            TextDelta(text="c"),
        )
        blocks = merge_events(records)
        ids = [b.block_id for b in blocks]
        assert ids == sorted(ids)
        assert len(set(ids)) == len(ids)  # all unique

    def test_appending_deltas_keeps_same_block_id(self):
        """Growing a text block doesn't change its block_id."""
        r1 = _make_records(TextDelta(text="a"))
        r2 = _make_records(TextDelta(text="a"), TextDelta(text="b"))

        b1 = merge_events(r1)
        b2 = merge_events(r2)

        assert b1[0].block_id == b2[0].block_id
        assert b1[0].data == "a"
        assert b2[0].data == "ab"

    def test_full_conversation_flow(self):
        records = _make_records(
            ModelStart(turn=1),
            ThinkingDelta(text="Let me "),
            ThinkingDelta(text="check..."),
            TextDelta(text="I'll look at "),
            TextDelta(text="the file."),
            ToolCallStart("id1", "bash", {"command": "ls"}),
            ToolResult("id1", "bash", "file.py"),
            TurnComplete(turn=1, has_tool_calls=True),
            TextDelta(text="Found it!"),
            AgentDone(reason="completed"),
        )
        blocks = merge_events(records)
        kinds = [b.kind for b in blocks]
        assert kinds == [
            "event",     # ModelStart
            "thinking",  # merged ThinkingDeltas
            "text",      # merged TextDeltas
            "event",     # ToolCallStart
            "event",     # ToolResult
            "event",     # TurnComplete
            "text",      # TextDelta
            "event",     # AgentDone
        ]
        assert blocks[1].data == "Let me check..."
        assert blocks[2].data == "I'll look at the file."
        assert blocks[6].data == "Found it!"


class TestEventToRenderable:
    """Test the event->Rich conversion for non-text events."""

    def test_tool_call_start(self):
        r = _event_to_renderable(ToolCallStart("id1", "bash", {"command": "ls"}))
        assert r is not None
        assert INDICATOR in r.plain
        assert "bash" in r.plain

    def test_tool_result_success(self):
        r = _event_to_renderable(ToolResult("id1", "bash", "output"))
        assert r is not None
        assert INDICATOR in r.plain

    def test_tool_result_error(self):
        r = _event_to_renderable(ToolResult("id1", "bash", "fail", is_error=True))
        assert r is not None
        assert INDICATOR in r.plain

    def test_tool_result_truncated(self):
        r = _event_to_renderable(ToolResult("id1", "bash", "x" * 200, was_truncated=True))
        assert r is not None
        assert "truncated" in r.plain.lower()

    def test_tool_progress(self):
        r = _event_to_renderable(ToolProgress("id1", "50%"))
        assert r is not None
        assert "50%" in r.plain

    def test_turn_complete(self):
        r = _event_to_renderable(TurnComplete(turn=3, has_tool_calls=False))
        assert r is not None
        assert r.plain == ""

    def test_error_recovery(self):
        r = _event_to_renderable(ErrorRecovery("rate_limit", 2, "retry"))
        assert r is not None
        assert INDICATOR in r.plain

    def test_agent_done_completed(self):
        r = _event_to_renderable(AgentDone(reason="completed"))
        assert r is not None
        assert "Done" in r.plain

    def test_agent_done_error(self):
        r = _event_to_renderable(AgentDone(reason="error", final_text="API failed"))
        assert r is not None
        assert "API failed" in r.plain

    def test_model_start_returns_spacer(self):
        r = _event_to_renderable(ModelStart(turn=1))
        assert r is not None
        assert r.plain == ""  # Empty spacer text


class TestTimeTravel:
    def test_slice_merges_text(self):
        """Slicing to cursor merges consecutive TextDeltas."""
        log = EventLog()
        state = AgentState(system_prompt="test")

        for i in range(5):
            log.append(TextDelta(text=f"chunk{i}"), state)

        sliced = log.slice(0, 5)
        blocks = merge_events(sliced)
        assert len(blocks) == 1
        assert blocks[0].data == "chunk0chunk1chunk2chunk3chunk4"

    def test_empty_log(self):
        log = EventLog()
        assert merge_events(log.all()) == []
