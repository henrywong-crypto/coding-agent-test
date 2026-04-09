"""Tests for tool executor — batching, concurrency, error handling.

Mirrors Claude Code's toolOrchestration.ts tests:
  - Partitioning into concurrent (read-only) and serial (write) batches
  - Concurrent execution within read-only batches
  - Serial execution for write tools
  - Error handling for unknown tools and execution errors
  - Concurrency limit enforcement
"""

from __future__ import annotations

import asyncio
import time

import pytest

from agent.events import ToolResult
from agent.tools.executor import (
    Batch,
    ToolCall,
    execute_tool_calls,
    partition_by_concurrency,
)
from agent.tools.registry import ToolRegistry

from conftest import FakeTool


# ======================================================================
# PARTITIONING
# ======================================================================


class TestPartitioning:
    """Like Claude Code's partitionToolCalls() in toolOrchestration.ts."""

    def test_empty_calls(self, registry):
        assert partition_by_concurrency([], registry) == []

    def test_all_read_only(self, registry):
        """All read-only tools → single concurrent batch."""
        registry.register(FakeTool("read_file", read_only=True))
        registry.register(FakeTool("grep", read_only=True))

        calls = [
            ToolCall("1", "read_file", {}),
            ToolCall("2", "grep", {}),
            ToolCall("3", "read_file", {}),
        ]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 1
        assert batches[0].concurrent is True
        assert len(batches[0].calls) == 3

    def test_all_write(self, registry):
        """All write tools → single serial batch."""
        registry.register(FakeTool("write_file", read_only=False))
        registry.register(FakeTool("bash", read_only=False))

        calls = [
            ToolCall("1", "write_file", {}),
            ToolCall("2", "bash", {}),
        ]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 1
        assert batches[0].concurrent is False
        assert len(batches[0].calls) == 2

    def test_mixed_read_write_read(self, registry):
        """[read, read, write, read] → 3 batches."""
        registry.register(FakeTool("read_file", read_only=True))
        registry.register(FakeTool("write_file", read_only=False))

        calls = [
            ToolCall("1", "read_file", {}),
            ToolCall("2", "read_file", {}),
            ToolCall("3", "write_file", {}),
            ToolCall("4", "read_file", {}),
        ]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 3
        assert batches[0].concurrent is True
        assert len(batches[0].calls) == 2
        assert batches[1].concurrent is False
        assert len(batches[1].calls) == 1
        assert batches[2].concurrent is True
        assert len(batches[2].calls) == 1

    def test_write_read_write(self, registry):
        """[write, read, write] → 3 batches."""
        registry.register(FakeTool("bash", read_only=False))
        registry.register(FakeTool("read_file", read_only=True))

        calls = [
            ToolCall("1", "bash", {}),
            ToolCall("2", "read_file", {}),
            ToolCall("3", "bash", {}),
        ]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 3
        assert [b.concurrent for b in batches] == [False, True, False]

    def test_single_tool(self, registry):
        """Single tool → single batch."""
        registry.register(FakeTool("read_file", read_only=True))

        calls = [ToolCall("1", "read_file", {})]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 1

    def test_unknown_tool_defaults_to_not_read_only(self, registry):
        """Unknown tools have is_read_only=False → serial batch."""
        calls = [ToolCall("1", "unknown", {})]
        batches = partition_by_concurrency(calls, registry)

        assert len(batches) == 1
        assert batches[0].concurrent is False


# ======================================================================
# EXECUTION
# ======================================================================


class TestExecution:
    """Test actual tool execution via execute_tool_calls."""

    async def test_single_tool_success(self, registry):
        """Single tool executes successfully."""
        tool = FakeTool("bash", read_only=False, output="hello world")
        registry.register(tool)

        calls = [ToolCall("tc1", "bash", {"command": "echo hello"})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert len(results) == 1
        assert results[0].output == "hello world"
        assert results[0].is_error is False
        assert results[0].tool_use_id == "tc1"
        assert results[0].name == "bash"

    async def test_unknown_tool_error(self, registry):
        """Unknown tool → error result, not an exception."""
        calls = [ToolCall("tc1", "nonexistent", {})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert len(results) == 1
        assert results[0].is_error is True
        assert "unknown tool" in results[0].output

    async def test_tool_exception_caught(self, registry):
        """Tool that raises → error result with message."""
        tool = FakeTool("bash", read_only=False, raises=RuntimeError("segfault"))
        registry.register(tool)

        calls = [ToolCall("tc1", "bash", {})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert len(results) == 1
        assert results[0].is_error is True
        assert "segfault" in results[0].output

    async def test_tool_input_passed_through(self, registry):
        """Tool receives the correct input dict."""
        tool = FakeTool("read_file", read_only=True, output="data")
        registry.register(tool)

        calls = [ToolCall("tc1", "read_file", {"path": "/tmp/test.py", "limit": 100})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert tool.call_args == [{"path": "/tmp/test.py", "limit": 100}]

    async def test_multiple_results_in_order(self, registry):
        """Multiple tools → results yielded in order."""
        for name in ["a", "b", "c"]:
            registry.register(FakeTool(name, read_only=True, output=f"out_{name}"))

        calls = [ToolCall(f"tc{i}", name, {}) for i, name in enumerate("abc")]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert [r.output for r in results] == ["out_a", "out_b", "out_c"]

    async def test_error_result_content_format(self, registry):
        """Verify error result content includes tool name."""
        tool = FakeTool("bash", read_only=False, raises=OSError("permission denied"))
        registry.register(tool)

        calls = [ToolCall("tc1", "bash", {})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert "bash" in results[0].output
        assert "permission denied" in results[0].output


# ======================================================================
# CONCURRENCY
# ======================================================================


class TestConcurrency:
    """Verify concurrent reads actually run in parallel, serial writes don't."""

    async def test_concurrent_reads_run_in_parallel(self, registry):
        """Read-only tools should run concurrently (faster than serial)."""
        for name in ["r1", "r2", "r3"]:
            registry.register(FakeTool(name, read_only=True, output="ok", delay=0.1))

        calls = [ToolCall(f"tc{i}", f"r{i+1}", {}) for i in range(3)]

        start = time.monotonic()
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)
        elapsed = time.monotonic() - start

        assert len(results) == 3
        # Concurrent: should take ~0.1s, not ~0.3s
        assert elapsed < 0.25

    async def test_serial_writes_run_sequentially(self, registry):
        """Write tools should run one at a time."""
        for name in ["w1", "w2"]:
            registry.register(FakeTool(name, read_only=False, output="ok", delay=0.1))

        calls = [ToolCall(f"tc{i}", f"w{i+1}", {}) for i in range(2)]

        start = time.monotonic()
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)
        elapsed = time.monotonic() - start

        assert len(results) == 2
        # Serial: should take ~0.2s
        assert elapsed >= 0.18

    async def test_mixed_batch_timing(self, registry):
        """[read, read, write, read] → concurrent reads, then serial write, then concurrent read."""
        registry.register(FakeTool("r", read_only=True, output="ok", delay=0.05))
        registry.register(FakeTool("w", read_only=False, output="ok", delay=0.05))

        calls = [
            ToolCall("1", "r", {}),
            ToolCall("2", "r", {}),
            ToolCall("3", "w", {}),
            ToolCall("4", "r", {}),
        ]

        start = time.monotonic()
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)
        elapsed = time.monotonic() - start

        assert len(results) == 4
        # 3 batches: concurrent(~0.05) + serial(~0.05) + concurrent(~0.05) ≈ 0.15
        assert elapsed < 0.25

    async def test_tool_is_error_output(self, registry):
        """Tool that returns is_error=True via ToolOutput."""
        tool = FakeTool("validate", read_only=True, output="invalid input", is_error=True)
        registry.register(tool)

        calls = [ToolCall("tc1", "validate", {})]
        results = []
        async for r in execute_tool_calls(calls, registry):
            results.append(r)

        assert results[0].is_error is True
        assert results[0].output == "invalid input"
