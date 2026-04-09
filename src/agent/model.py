"""Anthropic streaming model client.

Wraps anthropic.AsyncAnthropic to yield agent events from a streaming
messages call. Accumulates the full assistant message and tool_use blocks.

IMPORTANT: Does NOT mutate AgentState. Token usage is returned in
ModelResponse — the loop creates a new state with updated totals.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anthropic

from agent.caching import add_cache_breakpoints, build_system_blocks
from agent.events import Event, TextDelta, ThinkingDelta, ToolCallStart
from agent.state import AgentState
from agent.tools import ToolSpec


@dataclass(slots=True)
class ModelResponse:
    """Aggregated result of one model call."""

    content_blocks: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCallStart] = field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


async def stream_model(
    client: anthropic.AsyncAnthropic,
    state: AgentState,
    tool_specs: list[ToolSpec],
) -> AsyncIterator[Event | ModelResponse]:
    """Stream a model call, yielding events as they arrive.

    The final item yielded is always a ModelResponse with the aggregated result.
    Does NOT mutate state — caller is responsible for token tracking.
    """
    tools = [s.to_api_dict() for s in tool_specs] if tool_specs else []

    # Build system blocks and apply prompt caching
    system_blocks = build_system_blocks(state.system_prompt) if state.system_prompt else None
    cached_messages, cached_system = add_cache_breakpoints(state.messages, system_blocks)

    kwargs: dict[str, Any] = {
        "model": state.model,
        "max_tokens": state.effective_max_tokens,
        "messages": cached_messages,
    }
    if cached_system:
        kwargs["system"] = cached_system
    if tools:
        kwargs["tools"] = tools

    # Extended thinking support
    if state.thinking_budget:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": state.thinking_budget}
        # Extended thinking requires higher max_tokens
        if kwargs["max_tokens"] < state.thinking_budget:
            kwargs["max_tokens"] = state.thinking_budget + 8192

    # Track content blocks as they stream in
    content_blocks: list[dict[str, Any]] = []
    current_block: dict[str, Any] | None = None
    tool_calls: list[ToolCallStart] = []
    stop_reason: str | None = None
    input_tokens = 0
    output_tokens = 0

    async with client.messages.stream(**kwargs) as stream:
        async for event in stream:
            match event.type:
                # --- Message-level events ---
                case "message_start":
                    if hasattr(event, "message") and event.message:
                        usage = getattr(event.message, "usage", None)
                        if usage:
                            input_tokens = getattr(usage, "input_tokens", 0)

                # --- Content block lifecycle ---
                case "content_block_start":
                    block = event.content_block
                    current_block = {
                        "type": block.type,
                        "index": event.index,
                    }
                    if block.type == "tool_use":
                        current_block["id"] = block.id
                        current_block["name"] = block.name
                        current_block["input_json"] = ""
                    elif block.type == "text":
                        current_block["text"] = ""
                    elif block.type == "thinking":
                        current_block["thinking"] = ""

                case "content_block_delta":
                    if current_block is None:
                        continue
                    delta = event.delta

                    if delta.type == "text_delta":
                        current_block["text"] += delta.text
                        yield TextDelta(text=delta.text)

                    elif delta.type == "thinking_delta":
                        current_block["thinking"] += delta.thinking
                        yield ThinkingDelta(text=delta.thinking)

                    elif delta.type == "input_json_delta":
                        current_block["input_json"] += delta.partial_json

                case "content_block_stop":
                    if current_block is None:
                        continue

                    if current_block["type"] == "tool_use":
                        import json

                        try:
                            parsed_input = json.loads(
                                current_block.get("input_json", "{}")
                            )
                        except json.JSONDecodeError:
                            parsed_input = {}

                        tc = ToolCallStart(
                            tool_use_id=current_block["id"],
                            name=current_block["name"],
                            input=parsed_input,
                        )
                        tool_calls.append(tc)
                        yield tc

                    content_blocks.append(current_block)
                    current_block = None

                # --- Message end ---
                case "message_delta":
                    delta = event.delta
                    stop_reason = getattr(delta, "stop_reason", None)
                    usage = getattr(event, "usage", None)
                    if usage:
                        output_tokens = getattr(usage, "output_tokens", 0)

    # Yield the aggregated response as the final item (no state mutation)
    yield ModelResponse(
        content_blocks=content_blocks,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
