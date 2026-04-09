"""Batched tool execution — concurrent reads, serial writes.

Features matching Claude Code:
  - Partition into concurrent (read-only) and serial (write) batches
  - Streaming tool progress via StreamingTool protocol
  - Tool result size budgeting with truncation
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from agent.events import ToolProgress, ToolResult
from agent.tools import DEFAULT_MAX_RESULT_CHARS, StreamingTool, ToolOutput
from agent.tools.registry import ToolRegistry

MAX_CONCURRENCY = 10

TRUNCATION_SUFFIX = "\n\n... [output truncated — exceeded {limit} chars, showing first {shown}]"


@dataclass(slots=True)
class ToolCall:
    """A tool invocation parsed from the model response."""

    tool_use_id: str
    name: str
    input: dict[str, Any]


@dataclass(slots=True)
class Batch:
    concurrent: bool
    calls: list[ToolCall] = field(default_factory=list)


def partition_by_concurrency(
    tool_calls: list[ToolCall],
    registry: ToolRegistry,
) -> list[Batch]:
    """Split tool calls into consecutive batches of read-only (concurrent)
    and mutating (serial) operations.

    e.g. [read, read, write, read] → [[read, read], [write], [read]]
    """
    if not tool_calls:
        return []

    batches: list[Batch] = []
    for tc in tool_calls:
        is_ro = registry.is_read_only(tc.name)
        if batches and batches[-1].concurrent == is_ro:
            batches[-1].calls.append(tc)
        else:
            batches.append(Batch(concurrent=is_ro, calls=[tc]))
    return batches


def _truncate_result(content: str, max_chars: int) -> tuple[str, bool]:
    """Truncate content if it exceeds max_chars. Returns (content, was_truncated)."""
    if max_chars <= 0 or len(content) <= max_chars:
        return content, False

    # Try to truncate at a newline boundary within the last 20% of the allowed range
    cutoff = max_chars
    newline_pos = content.rfind("\n", int(max_chars * 0.8), max_chars)
    if newline_pos > 0:
        cutoff = newline_pos

    truncated = content[:cutoff] + TRUNCATION_SUFFIX.format(
        limit=max_chars, shown=cutoff
    )
    return truncated, True


async def _run_one(
    tc: ToolCall, registry: ToolRegistry
) -> AsyncIterator[ToolProgress | ToolResult]:
    """Execute a single tool call, yielding progress and final result."""
    tool = registry.get(tc.name)
    if tool is None:
        yield ToolResult(
            tool_use_id=tc.tool_use_id,
            name=tc.name,
            output=f"Error: unknown tool '{tc.name}'",
            is_error=True,
        )
        return

    max_chars = tool.spec.max_result_chars

    # Validate input before execution
    if hasattr(tool, "validate_input"):
        error = tool.validate_input(tc.input)
        if error:
            yield ToolResult(
                tool_use_id=tc.tool_use_id,
                name=tc.name,
                output=f"Error: {error}",
                is_error=True,
            )
            return

    try:
        # Check if tool supports streaming
        if isinstance(tool, StreamingTool):
            final_output: ToolOutput | None = None
            async for item in tool.stream_execute(tc.input):
                if isinstance(item, ToolOutput):
                    final_output = item
                elif isinstance(item, str):
                    yield ToolProgress(tool_use_id=tc.tool_use_id, data=item)

            if final_output is None:
                final_output = ToolOutput(content="(tool completed with no output)")

            content, was_truncated = _truncate_result(final_output.content, max_chars)
            yield ToolResult(
                tool_use_id=tc.tool_use_id,
                name=tc.name,
                output=content,
                is_error=final_output.is_error,
                was_truncated=was_truncated,
            )
        else:
            out: ToolOutput = await tool.execute(tc.input)
            content, was_truncated = _truncate_result(out.content, max_chars)
            yield ToolResult(
                tool_use_id=tc.tool_use_id,
                name=tc.name,
                output=content,
                is_error=out.is_error,
                was_truncated=was_truncated,
            )

    except Exception as exc:
        yield ToolResult(
            tool_use_id=tc.tool_use_id,
            name=tc.name,
            output=f"Error executing {tc.name}: {exc}",
            is_error=True,
        )


async def execute_tool_calls(
    tool_calls: list[ToolCall],
    registry: ToolRegistry,
) -> AsyncIterator[ToolProgress | ToolResult]:
    """Execute tool calls in batches, yielding progress and results.

    Read-only tools run concurrently (up to MAX_CONCURRENCY).
    Mutating tools run one-by-one.
    """
    batches = partition_by_concurrency(tool_calls, registry)

    for batch in batches:
        if batch.concurrent:
            # Run read-only tools concurrently with a semaphore.
            # Collect all events per tool, then yield in order.
            sem = asyncio.Semaphore(MAX_CONCURRENCY)

            async def _bounded(tc: ToolCall) -> list[ToolProgress | ToolResult]:
                async with sem:
                    events = []
                    async for ev in _run_one(tc, registry):
                        events.append(ev)
                    return events

            all_events = await asyncio.gather(*[_bounded(tc) for tc in batch.calls])
            for tool_events in all_events:
                for ev in tool_events:
                    yield ev
        else:
            # Run mutating tools serially
            for tc in batch.calls:
                async for ev in _run_one(tc, registry):
                    yield ev
