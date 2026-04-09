"""Tests for EventLog, EventRecord, and StateSnapshot."""

from __future__ import annotations

import threading

import pytest

from agent.events import AgentDone, ModelStart, TextDelta, ToolCallStart, ToolResult, TurnComplete
from agent.state import AgentState, Transition
from agent.ui.event_log import EventLog, EventRecord, StateSnapshot


class TestStateSnapshot:
    def test_from_state(self):
        state = AgentState(
            system_prompt="test",
            turn=3,
            model="claude-sonnet-4-20250514",
            total_input_tokens=5000,
            total_output_tokens=2000,
            messages=[{"role": "user", "content": "hi"}] * 5,
            transition=Transition(reason="next_turn"),
        )
        snap = StateSnapshot.from_state(state)
        assert snap.turn == 3
        assert snap.model == "claude-sonnet-4-20250514"
        assert snap.total_input_tokens == 5000
        assert snap.total_output_tokens == 2000
        assert snap.message_count == 5
        assert snap.transition_reason == "next_turn"

    def test_from_state_no_transition(self):
        state = AgentState(system_prompt="test")
        snap = StateSnapshot.from_state(state)
        assert snap.transition_reason == ""

    def test_empty(self):
        snap = StateSnapshot.empty()
        assert snap.turn == 0
        assert snap.model == ""
        assert snap.total_input_tokens == 0

    def test_frozen(self):
        snap = StateSnapshot.empty()
        with pytest.raises(AttributeError):
            snap.turn = 5  # type: ignore


class TestEventLog:
    def test_append_and_len(self):
        log = EventLog()
        assert len(log) == 0

        state = AgentState(system_prompt="test", turn=1)
        log.append(ModelStart(turn=1), state)
        assert len(log) == 1

    def test_append_returns_record(self):
        log = EventLog()
        state = AgentState(system_prompt="test", turn=1)
        record = log.append(ModelStart(turn=1), state)

        assert isinstance(record, EventRecord)
        assert record.index == 0
        assert isinstance(record.event, ModelStart)
        assert record.state_snapshot.turn == 1

    def test_ordering(self):
        log = EventLog()
        state = AgentState(system_prompt="test")

        log.append(ModelStart(turn=1), state)
        log.append(TextDelta(text="hello"), state)
        log.append(TurnComplete(turn=1, has_tool_calls=False), state)

        records = log.all()
        assert len(records) == 3
        assert isinstance(records[0].event, ModelStart)
        assert isinstance(records[1].event, TextDelta)
        assert isinstance(records[2].event, TurnComplete)

    def test_indices_sequential(self):
        log = EventLog()
        state = AgentState(system_prompt="test")

        for i in range(5):
            log.append(TextDelta(text=f"chunk {i}"), state)

        records = log.all()
        assert [r.index for r in records] == [0, 1, 2, 3, 4]

    def test_timestamps_monotonic(self):
        log = EventLog()
        state = AgentState(system_prompt="test")

        for _ in range(3):
            log.append(TextDelta(text="x"), state)

        records = log.all()
        for i in range(1, len(records)):
            assert records[i].timestamp >= records[i - 1].timestamp

    def test_all_returns_copy(self):
        log = EventLog()
        state = AgentState(system_prompt="test")
        log.append(TextDelta(text="a"), state)

        all1 = log.all()
        log.append(TextDelta(text="b"), state)
        all2 = log.all()

        assert len(all1) == 1
        assert len(all2) == 2

    def test_slice(self):
        log = EventLog()
        state = AgentState(system_prompt="test")

        for i in range(10):
            log.append(TextDelta(text=f"t{i}"), state)

        s = log.slice(0, 5)
        assert len(s) == 5
        assert s[0].event.text == "t0"
        assert s[4].event.text == "t4"

    def test_slice_empty_range(self):
        log = EventLog()
        assert log.slice(0, 0) == []

    def test_slice_full(self):
        log = EventLog()
        state = AgentState(system_prompt="test")
        log.append(TextDelta(text="a"), state)
        log.append(TextDelta(text="b"), state)

        assert len(log.slice(0, 100)) == 2  # clamp to actual length

    def test_getitem(self):
        log = EventLog()
        state = AgentState(system_prompt="test")
        log.append(ModelStart(turn=1), state)
        log.append(TextDelta(text="hello"), state)

        assert isinstance(log[0].event, ModelStart)
        assert isinstance(log[1].event, TextDelta)

    def test_getitem_out_of_range(self):
        log = EventLog()
        with pytest.raises(IndexError):
            _ = log[0]

    def test_latest_snapshot_empty(self):
        log = EventLog()
        snap = log.latest_snapshot
        assert snap.turn == 0
        assert snap.model == ""

    def test_latest_snapshot(self):
        log = EventLog()
        s1 = AgentState(system_prompt="test", turn=1, model="sonnet")
        s2 = AgentState(system_prompt="test", turn=2, model="opus")

        log.append(ModelStart(turn=1), s1)
        log.append(ModelStart(turn=2), s2)

        assert log.latest_snapshot.turn == 2
        assert log.latest_snapshot.model == "opus"

    def test_clear(self):
        log = EventLog()
        state = AgentState(system_prompt="test")
        log.append(TextDelta(text="a"), state)
        log.append(TextDelta(text="b"), state)
        assert len(log) == 2

        log.clear()
        assert len(log) == 0
        assert log.all() == []

    def test_append_without_state(self):
        log = EventLog()
        record = log.append(TextDelta(text="hello"))
        assert record.state_snapshot.turn == 0
        assert record.state_snapshot.model == ""

    def test_state_snapshots_vary_per_event(self):
        """Each event captures the state at its point in time."""
        log = EventLog()
        s1 = AgentState(system_prompt="test", turn=1, total_input_tokens=100)
        s2 = AgentState(system_prompt="test", turn=2, total_input_tokens=500)

        log.append(ModelStart(turn=1), s1)
        log.append(ModelStart(turn=2), s2)

        assert log[0].state_snapshot.total_input_tokens == 100
        assert log[1].state_snapshot.total_input_tokens == 500

    def test_thread_safety(self):
        """Concurrent appends from multiple threads don't corrupt the log."""
        log = EventLog()
        state = AgentState(system_prompt="test")
        n_threads = 10
        n_per_thread = 100

        def append_many():
            for i in range(n_per_thread):
                log.append(TextDelta(text=f"t{i}"), state)

        threads = [threading.Thread(target=append_many) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(log) == n_threads * n_per_thread
        # All indices should be unique and sequential
        indices = [r.index for r in log.all()]
        assert sorted(indices) == list(range(n_threads * n_per_thread))
