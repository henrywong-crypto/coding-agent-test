"""Coding agent with Lua-scriptable hooks."""

from agent.events import (
    AgentDone,
    ErrorRecovery,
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
from agent.state import AgentState, Transition

__all__ = [
    "agent_loop",
    "AgentDone",
    "AgentState",
    "ErrorRecovery",
    "Event",
    "ModelStart",
    "TextDelta",
    "ThinkingDelta",
    "ToolCallStart",
    "ToolProgress",
    "ToolResult",
    "Transition",
    "TurnComplete",
]
