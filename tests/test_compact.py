"""Tests for context compaction."""

from __future__ import annotations

import pytest

from agent.compact import _format_messages_for_summary


class TestFormatMessagesForSummary:
    def test_text_messages(self):
        messages = [
            {"role": "user", "content": "Fix the bug"},
            {"role": "assistant", "content": "I'll look at it."},
        ]
        result = _format_messages_for_summary(messages)
        assert "user: Fix the bug" in result
        assert "assistant: I'll look at it." in result

    def test_block_content(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "name": "bash", "input": {}},
                ],
            },
        ]
        result = _format_messages_for_summary(messages)
        assert "Let me check." in result
        assert "[tool_use: bash]" in result

    def test_tool_result(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "id1",
                        "content": "file contents here",
                        "is_error": False,
                    },
                ],
            },
        ]
        result = _format_messages_for_summary(messages)
        assert "[tool_result: file contents here]" in result

    def test_error_tool_result(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "id1",
                        "content": "command failed",
                        "is_error": True,
                    },
                ],
            },
        ]
        result = _format_messages_for_summary(messages)
        assert "[tool_ERROR: command failed]" in result

    def test_thinking_block(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me reason..."},
                    {"type": "text", "text": "Answer here."},
                ],
            },
        ]
        result = _format_messages_for_summary(messages)
        assert "[thinking]" in result
        assert "Answer here." in result

    def test_truncation(self):
        long_content = "x" * 5000
        messages = [{"role": "user", "content": long_content}]
        result = _format_messages_for_summary(messages)
        # Should be truncated to 2000 chars
        assert len(result) < 2100

    def test_empty_messages(self):
        assert _format_messages_for_summary([]) == ""
