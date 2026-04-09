"""Append-only event log with state snapshots.

The EventLog is the shared data structure between the live panel and the
time machine. Every event the agent loop yields gets wrapped with a timestamp
and a lightweight state snapshot, then appended. Both modes read from the
same log — live reads all(), time machine reads slice(0, cursor).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from agent.events import Event
from agent.state import AgentState


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    """Lightweight snapshot of agent state at a point in time."""

    turn: int
    model: str
    total_input_tokens: int
    total_output_tokens: int
    message_count: int
    transition_reason: str

    @staticmethod
    def from_state(state: AgentState) -> StateSnapshot:
        return StateSnapshot(
            turn=state.turn,
            model=state.model,
            total_input_tokens=state.total_input_tokens,
            total_output_tokens=state.total_output_tokens,
            message_count=len(state.messages),
            transition_reason=state.transition.reason if state.transition else "",
        )

    @staticmethod
    def empty() -> StateSnapshot:
        return StateSnapshot(
            turn=0,
            model="",
            total_input_tokens=0,
            total_output_tokens=0,
            message_count=0,
            transition_reason="",
        )


@dataclass(frozen=True, slots=True)
class EventRecord:
    """A timestamped event with state snapshot."""

    index: int
    timestamp: float
    event: Event
    state_snapshot: StateSnapshot


class EventLog:
    """Thread-safe, append-only log of agent events.

    Used by both live mode (reads tail) and time machine mode (reads any slice).
    """

    def __init__(self) -> None:
        self._records: list[EventRecord] = []
        self._lock = threading.Lock()

    def append(self, event: Event, state: AgentState | None = None) -> EventRecord:
        """Append an event with its state snapshot. Thread-safe."""
        snapshot = StateSnapshot.from_state(state) if state else StateSnapshot.empty()
        with self._lock:
            record = EventRecord(
                index=len(self._records),
                timestamp=time.monotonic(),
                event=event,
                state_snapshot=snapshot,
            )
            self._records.append(record)
            return record

    def all(self) -> list[EventRecord]:
        """Return all records. Thread-safe read."""
        with self._lock:
            return list(self._records)

    def slice(self, start: int, end: int) -> list[EventRecord]:
        """Return records[start:end]. Thread-safe read."""
        with self._lock:
            return list(self._records[start:end])

    def __getitem__(self, index: int) -> EventRecord:
        with self._lock:
            return self._records[index]

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def latest_snapshot(self) -> StateSnapshot:
        """State snapshot from the most recent event, or empty."""
        with self._lock:
            if self._records:
                return self._records[-1].state_snapshot
            return StateSnapshot.empty()

    def clear(self) -> None:
        """Clear all records."""
        with self._lock:
            self._records.clear()
