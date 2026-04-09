"""Shared test fixtures and mock infrastructure.

Mirrors Claude Code's approach: mock the streaming API client to control
exactly what events the model "returns", then verify the agent loop's
behavior against those controlled responses.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.events import (
    AgentDone,
    Event,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolProgress,
    ToolResult,
    TurnComplete,
)
from agent.loop import agent_loop
from agent.lua_hooks import LuaHooks
from agent.model import ModelResponse
from agent.state import AgentState
from agent.tools import Tool, ToolOutput, ToolSpec
from agent.tools.executor import ToolCall
from agent.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Prevent tests from writing to real ~/.claude/history.jsonl
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate_config(tmp_path, monkeypatch):
    """Route all config I/O to a temp dir so tests never touch real history."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))


# ---------------------------------------------------------------------------
# Fake streaming event objects (mimic anthropic SDK event shapes)
# ---------------------------------------------------------------------------


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50


@dataclass
class FakeMessage:
    usage: FakeUsage = field(default_factory=FakeUsage)


@dataclass
class FakeStreamEvent:
    type: str
    # Optional fields set per-event
    message: FakeMessage | None = None
    content_block: Any = None
    index: int = 0
    delta: Any = None
    usage: FakeUsage | None = None


@dataclass
class FakeContentBlock:
    type: str
    id: str = ""
    name: str = ""
    text: str = ""
    thinking: str = ""


@dataclass
class FakeDelta:
    type: str
    text: str = ""
    thinking: str = ""
    partial_json: str = ""
    stop_reason: str | None = None


# ---------------------------------------------------------------------------
# Mock stream builder — creates a sequence of streaming events
# ---------------------------------------------------------------------------


def make_text_events(text: str) -> list[FakeStreamEvent]:
    """Create streaming events for a simple text response."""
    return [
        FakeStreamEvent(
            type="message_start",
            message=FakeMessage(usage=FakeUsage(input_tokens=100)),
        ),
        FakeStreamEvent(
            type="content_block_start",
            index=0,
            content_block=FakeContentBlock(type="text"),
        ),
        FakeStreamEvent(
            type="content_block_delta",
            index=0,
            delta=FakeDelta(type="text_delta", text=text),
        ),
        FakeStreamEvent(type="content_block_stop", index=0),
        FakeStreamEvent(
            type="message_delta",
            delta=FakeDelta(type="message_delta", stop_reason="end_turn"),
            usage=FakeUsage(output_tokens=50),
        ),
    ]


def make_tool_use_events(
    tool_use_id: str, name: str, input_dict: dict[str, Any]
) -> list[FakeStreamEvent]:
    """Create streaming events for a tool_use block."""
    input_json = json.dumps(input_dict)
    return [
        FakeStreamEvent(
            type="content_block_start",
            index=0,
            content_block=FakeContentBlock(type="tool_use", id=tool_use_id, name=name),
        ),
        FakeStreamEvent(
            type="content_block_delta",
            index=0,
            delta=FakeDelta(type="input_json_delta", partial_json=input_json),
        ),
        FakeStreamEvent(type="content_block_stop", index=0),
    ]


def make_tool_and_text_events(
    tool_use_id: str,
    name: str,
    input_dict: dict[str, Any],
    text: str = "",
) -> list[FakeStreamEvent]:
    """Create events for a response with both text and tool_use."""
    events = [
        FakeStreamEvent(
            type="message_start",
            message=FakeMessage(usage=FakeUsage(input_tokens=100)),
        ),
    ]
    if text:
        events += [
            FakeStreamEvent(
                type="content_block_start",
                index=0,
                content_block=FakeContentBlock(type="text"),
            ),
            FakeStreamEvent(
                type="content_block_delta",
                index=0,
                delta=FakeDelta(type="text_delta", text=text),
            ),
            FakeStreamEvent(type="content_block_stop", index=0),
        ]

    idx = 1 if text else 0
    events += [
        FakeStreamEvent(
            type="content_block_start",
            index=idx,
            content_block=FakeContentBlock(type="tool_use", id=tool_use_id, name=name),
        ),
        FakeStreamEvent(
            type="content_block_delta",
            index=idx,
            delta=FakeDelta(type="input_json_delta", partial_json=json.dumps(input_dict)),
        ),
        FakeStreamEvent(type="content_block_stop", index=idx),
        FakeStreamEvent(
            type="message_delta",
            delta=FakeDelta(type="message_delta", stop_reason="tool_use"),
            usage=FakeUsage(output_tokens=50),
        ),
    ]
    return events


def make_thinking_events(thinking: str, text: str) -> list[FakeStreamEvent]:
    """Create events for a response with thinking + text."""
    return [
        FakeStreamEvent(
            type="message_start",
            message=FakeMessage(usage=FakeUsage(input_tokens=100)),
        ),
        FakeStreamEvent(
            type="content_block_start",
            index=0,
            content_block=FakeContentBlock(type="thinking"),
        ),
        FakeStreamEvent(
            type="content_block_delta",
            index=0,
            delta=FakeDelta(type="thinking_delta", thinking=thinking),
        ),
        FakeStreamEvent(type="content_block_stop", index=0),
        FakeStreamEvent(
            type="content_block_start",
            index=1,
            content_block=FakeContentBlock(type="text"),
        ),
        FakeStreamEvent(
            type="content_block_delta",
            index=1,
            delta=FakeDelta(type="text_delta", text=text),
        ),
        FakeStreamEvent(type="content_block_stop", index=1),
        FakeStreamEvent(
            type="message_delta",
            delta=FakeDelta(type="message_delta", stop_reason="end_turn"),
            usage=FakeUsage(output_tokens=50),
        ),
    ]


# ---------------------------------------------------------------------------
# Mock Anthropic client — simulates the streaming API
# ---------------------------------------------------------------------------


class MockStreamContext:
    """Async context manager that yields pre-configured streaming events."""

    def __init__(self, events: list[FakeStreamEvent]) -> None:
        self._events = events

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def __aiter__(self):
        return self._iter_events()

    async def _iter_events(self):
        for event in self._events:
            yield event


class MockMessages:
    """Mock for client.messages with a .stream() method."""

    def __init__(self) -> None:
        self._responses: list[list[FakeStreamEvent]] = []
        self._call_count = 0
        self._call_args: list[dict[str, Any]] = []

    def add_response(self, events: list[FakeStreamEvent]) -> None:
        """Queue a response for the next .stream() call."""
        self._responses.append(events)

    def stream(self, **kwargs) -> MockStreamContext:
        """Return a mock stream context."""
        self._call_args.append(kwargs)
        if self._call_count < len(self._responses):
            events = self._responses[self._call_count]
        else:
            # Default: empty text response
            events = make_text_events("")
        self._call_count += 1
        return MockStreamContext(events)

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def call_args_list(self) -> list[dict[str, Any]]:
        return self._call_args


class MockClient:
    """Mock anthropic.AsyncAnthropic client."""

    def __init__(self) -> None:
        self.messages = MockMessages()


# ---------------------------------------------------------------------------
# Fake tool implementations
# ---------------------------------------------------------------------------


class FakeTool:
    """A configurable fake tool for testing."""

    def __init__(
        self,
        name: str,
        *,
        read_only: bool = True,
        output: str = "ok",
        is_error: bool = False,
        delay: float = 0.0,
        raises: Exception | None = None,
    ):
        self._spec = ToolSpec(
            name=name,
            description=f"Fake tool: {name}",
            input_schema={"type": "object", "properties": {}},
        )
        self._read_only = read_only
        self._output = output
        self._is_error = is_error
        self._delay = delay
        self._raises = raises
        self.call_count = 0
        self.call_args: list[dict[str, Any]] = []

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        self.call_count += 1
        self.call_args.append(input)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._raises:
            raise self._raises
        return ToolOutput(content=self._output, is_error=self._is_error)


# ---------------------------------------------------------------------------
# Helper to collect all events from agent_loop
# ---------------------------------------------------------------------------


async def collect_events(
    prompt: str,
    state: AgentState,
    tools: ToolRegistry,
    client: MockClient,
    hooks: LuaHooks | None = None,
) -> list[Event]:
    """Run the agent loop to completion and return all events."""
    events = []
    async for event in agent_loop(
        prompt,
        state=state,
        tools=tools,
        client=client,  # type: ignore[arg-type]
        hooks=hooks,
    ):
        events.append(event)
    return events


def events_of_type(events: list[Event], cls: type) -> list:
    """Filter events by type."""
    return [e for e in events if isinstance(e, cls)]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def client() -> MockClient:
    return MockClient()


@pytest.fixture
def state() -> AgentState:
    return AgentState(system_prompt="You are a test agent.")


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()
