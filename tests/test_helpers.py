"""Tests for internal loop helpers: _build_assistant_message, _extract_text."""

from __future__ import annotations

import pytest

from agent.events import ToolCallStart
from agent.loop import _build_assistant_message, _extract_text


class TestBuildAssistantMessage:
    def test_text_block(self):
        blocks = [{"type": "text", "text": "Hello"}]
        msg = _build_assistant_message(blocks, [])
        assert msg == {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello"}],
        }

    def test_thinking_block(self):
        blocks = [{"type": "thinking", "thinking": "Let me think..."}]
        msg = _build_assistant_message(blocks, [])
        assert msg["content"][0] == {
            "type": "thinking",
            "thinking": "Let me think...",
        }

    def test_tool_use_block(self):
        blocks = [
            {
                "type": "tool_use",
                "id": "tc1",
                "name": "bash",
                "input_json": '{"command": "ls"}',
            }
        ]
        msg = _build_assistant_message(blocks, [])
        assert msg["content"][0] == {
            "type": "tool_use",
            "id": "tc1",
            "name": "bash",
            "input": {"command": "ls"},
        }

    def test_tool_use_invalid_json(self):
        blocks = [
            {
                "type": "tool_use",
                "id": "tc1",
                "name": "bash",
                "input_json": "invalid json{{{",
            }
        ]
        msg = _build_assistant_message(blocks, [])
        assert msg["content"][0]["input"] == {}

    def test_tool_use_missing_input_json(self):
        blocks = [{"type": "tool_use", "id": "tc1", "name": "bash"}]
        msg = _build_assistant_message(blocks, [])
        assert msg["content"][0]["input"] == {}

    def test_multiple_blocks(self):
        blocks = [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "answer"},
            {
                "type": "tool_use",
                "id": "tc1",
                "name": "bash",
                "input_json": "{}",
            },
        ]
        msg = _build_assistant_message(blocks, [])
        assert len(msg["content"]) == 3
        assert msg["content"][0]["type"] == "thinking"
        assert msg["content"][1]["type"] == "text"
        assert msg["content"][2]["type"] == "tool_use"

    def test_empty_blocks(self):
        msg = _build_assistant_message([], [])
        assert msg == {"role": "assistant", "content": []}

    def test_unknown_block_type_ignored(self):
        blocks = [{"type": "unknown_type", "data": "stuff"}]
        msg = _build_assistant_message(blocks, [])
        assert msg["content"] == []


class TestExtractText:
    def test_single_text_block(self):
        msg = {"content": [{"type": "text", "text": "Hello"}]}
        assert _extract_text(msg) == "Hello"

    def test_multiple_text_blocks(self):
        msg = {
            "content": [
                {"type": "text", "text": "line 1"},
                {"type": "text", "text": "line 2"},
            ]
        }
        assert _extract_text(msg) == "line 1\nline 2"

    def test_no_text_blocks(self):
        msg = {"content": [{"type": "tool_use", "id": "tc1"}]}
        assert _extract_text(msg) is None

    def test_empty_content(self):
        msg = {"content": []}
        assert _extract_text(msg) is None

    def test_missing_content_key(self):
        msg = {}
        assert _extract_text(msg) is None

    def test_mixed_blocks_extracts_text_only(self):
        msg = {
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "answer"},
                {"type": "tool_use", "id": "tc1"},
            ]
        }
        assert _extract_text(msg) == "answer"
