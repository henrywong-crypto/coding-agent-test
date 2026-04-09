"""Event types yielded by the agent loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union


@dataclass(slots=True)
class ModelStart:
    """Model API call is starting."""

    turn: int


@dataclass(slots=True)
class TextDelta:
    """Streaming text chunk from model."""

    text: str


@dataclass(slots=True)
class ThinkingDelta:
    """Streaming thinking chunk from model."""

    text: str


@dataclass(slots=True)
class ToolCallStart:
    """Model wants to call a tool."""

    tool_use_id: str
    name: str
    input: dict[str, Any]


@dataclass(slots=True)
class ToolResult:
    """Result from executing a tool."""

    tool_use_id: str
    name: str
    output: str
    is_error: bool = False
    was_truncated: bool = False


@dataclass(slots=True)
class ToolProgress:
    """Progress update from a long-running tool."""

    tool_use_id: str
    data: str


@dataclass(slots=True)
class TurnComplete:
    """A model turn finished (may continue if tools were called)."""

    turn: int
    has_tool_calls: bool


@dataclass(slots=True)
class ErrorRecovery:
    """An error was caught and a recovery path is being attempted.

    Like Claude Code's withheld error + retry pattern.
    """

    error_type: str  # "max_output_tokens" | "rate_limit" | "overloaded" | "prompt_too_long"
    attempt: int
    action: str  # "escalate" | "retry" | "recovery" | "abort"


@dataclass(slots=True)
class AgentDone:
    """Agent loop terminated."""

    reason: str  # "completed" | "max_turns" | "interrupted" | "error" | "prompt_too_long"
    final_text: str | None = None


@dataclass(slots=True)
class PermissionRequest:
    """A tool needs user approval before execution."""

    tool_use_id: str
    tool_name: str
    tool_input: dict[str, Any]
    reason: str
    path: str | None = None  # File path if applicable


@dataclass(slots=True)
class PermissionResponse:
    """User responded to a permission request."""

    tool_use_id: str
    allowed: bool
    save_rule: bool = False  # If True, save as permanent allow/deny


Event = Union[
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolResult,
    ToolProgress,
    TurnComplete,
    ErrorRecovery,
    AgentDone,
    PermissionRequest,
    PermissionResponse,
]
