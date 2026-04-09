"""Tests for message renderers."""

from __future__ import annotations

import pytest

from agent.ui.messages import (
    INDICATOR,
    render_done,
    render_error_recovery,
    render_text_delta,
    render_thinking,
    render_tool_call,
    render_tool_progress,
    render_tool_result,
    render_tool_running,
    render_turn_separator,
    render_user_prompt,
)


class TestRenderUserPrompt:
    def test_basic(self):
        t = render_user_prompt("hello world")
        assert "❯" in t.plain
        assert "hello world" in t.plain

    def test_empty(self):
        t = render_user_prompt("")
        assert "❯" in t.plain


class TestRenderTextDelta:
    def test_basic(self):
        t = render_text_delta("Hello!")
        assert "Hello!" in t.plain

    def test_empty(self):
        t = render_text_delta("")
        # Contains bracket prefix even for empty text
        assert "\u23bf" in t.plain


class TestRenderThinking:
    def test_collapsed_default(self):
        t = render_thinking("Let me consider...")
        assert "∴" in t.plain
        assert "Thinking" in t.plain
        # Collapsed: should NOT contain the actual thinking text
        assert "Let me consider..." not in t.plain

    def test_expanded(self):
        t = render_thinking("Let me consider...", collapsed=False)
        assert "∴" in t.plain
        assert "Thinking" in t.plain
        assert "Let me consider..." in t.plain

    def test_has_dim_style(self):
        t = render_thinking("hmm")
        spans = t._spans
        # Uses DIM_TEXT color or italic style for thinking blocks
        assert any("italic" in str(s.style) or "136" in str(s.style) for s in spans)


class TestRenderToolCall:
    def test_basic(self):
        t = render_tool_call("bash", {"command": "ls"})
        assert INDICATOR in t.plain
        assert "bash" in t.plain
        assert "> ls" in t.plain

    def test_long_input_truncated(self):
        t = render_tool_call("bash", {"command": "a" * 200})
        assert "\u2026" in t.plain

    def test_empty_input(self):
        t = render_tool_call("bash", {})
        assert "bash" in t.plain

    def test_multiple_args(self):
        t = render_tool_call("edit", {"path": "x.py", "old": "a", "new": "b"})
        assert "path=" in t.plain
        assert "old=" in t.plain


class TestRenderToolResult:
    def test_success(self):
        t = render_tool_result("bash", "output here", is_error=False)
        assert INDICATOR in t.plain

    def test_error(self):
        t = render_tool_result("bash", "command not found", is_error=True)
        assert INDICATOR in t.plain
        assert "command not found" in t.plain

    def test_truncated(self):
        t = render_tool_result("read_file", "x" * 200, was_truncated=True)
        assert "truncated" in t.plain.lower()

    def test_not_truncated(self):
        t = render_tool_result("read_file", "small output")
        assert "truncated" not in t.plain.lower()

    def test_long_output_shows_char_count(self):
        t = render_tool_result("read_file", "x" * 500)
        assert "500" in t.plain

    def test_short_output_shows_content(self):
        t = render_tool_result("bash", "hello world")
        assert "hello world" in t.plain

    def test_multiline_error_shows_lines(self):
        t = render_tool_result("bash", "Error: bad\nLine 2\nLine 3", is_error=True)
        assert "Error: bad" in t.plain
        assert "Line 2" in t.plain  # Now shows multiple error lines


class TestRenderToolProgress:
    def test_basic(self):
        t = render_tool_progress("Compiling 50%...")
        assert INDICATOR in t.plain
        assert "Compiling 50%..." in t.plain


class TestRenderToolRunning:
    def test_basic(self):
        t = render_tool_running("bash")
        assert INDICATOR in t.plain
        assert "bash" in t.plain
        assert "running\u2026" in t.plain


class TestRenderErrorRecovery:
    def test_rate_limit(self):
        t = render_error_recovery("rate_limit", 2, "retry")
        assert INDICATOR in t.plain
        assert "rate_limit" in t.plain
        assert "retry" in t.plain
        assert "attempt 2" in t.plain

    def test_max_output_tokens(self):
        t = render_error_recovery("max_output_tokens", 0, "escalate")
        assert "escalate" in t.plain


class TestRenderTurnSeparator:
    def test_basic(self):
        t = render_turn_separator(3)
        assert t.plain == ""


class TestRenderDone:
    def test_completed(self):
        t = render_done("completed")
        assert "Done" in t.plain
        assert INDICATOR in t.plain

    def test_error(self):
        t = render_done("error", "API failed")
        assert "Error" in t.plain
        assert "API failed" in t.plain

    def test_max_turns(self):
        t = render_done("max_turns")
        assert "max turns" in t.plain

    def test_interrupted(self):
        t = render_done("interrupted")
        assert "Interrupted" in t.plain

    def test_prompt_too_long(self):
        t = render_done("prompt_too_long")
        assert "prompt too long" in t.plain

    def test_unknown_reason(self):
        t = render_done("unknown_reason")
        assert "unknown_reason" in t.plain
