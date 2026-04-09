"""Tests for prompt caching — cache_control marker placement."""

from __future__ import annotations

import pytest

from agent.caching import add_cache_breakpoints, build_system_blocks


class TestBuildSystemBlocks:
    def test_basic(self):
        blocks = build_system_blocks("You are a helpful agent.")
        assert len(blocks) == 1
        assert blocks[0]["type"] == "text"
        assert blocks[0]["text"] == "You are a helpful agent."

    def test_empty(self):
        assert build_system_blocks("") == []


class TestAddCacheBreakpoints:
    def test_system_prompt_gets_cache_control(self):
        system = [{"type": "text", "text": "System prompt"}]
        _, cached_system = add_cache_breakpoints([], system)
        assert cached_system[0]["cache_control"] == {"type": "ephemeral"}

    def test_last_user_message_gets_cache_control(self):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": "second"},
        ]
        cached_msgs, _ = add_cache_breakpoints(messages, None)

        # Last user message (index 2) should have cache_control
        last_user = cached_msgs[2]
        # String content gets converted to block format
        assert isinstance(last_user["content"], list)
        assert last_user["content"][0]["cache_control"] == {"type": "ephemeral"}

    def test_only_last_user_message_marked(self):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        ]
        cached_msgs, _ = add_cache_breakpoints(messages, None)

        # First user message should NOT have cache_control
        first = cached_msgs[0]
        if isinstance(first["content"], str):
            pass  # No cache_control possible on string
        elif isinstance(first["content"], list):
            assert "cache_control" not in first["content"][0]

    def test_list_content_last_block_marked(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "id1", "content": "ok"},
                    {"type": "tool_result", "tool_use_id": "id2", "content": "ok"},
                ],
            },
        ]
        cached_msgs, _ = add_cache_breakpoints(messages, None)

        blocks = cached_msgs[0]["content"]
        # Only last block gets cache_control
        assert "cache_control" not in blocks[0]
        assert blocks[1]["cache_control"] == {"type": "ephemeral"}

    def test_does_not_mutate_originals(self):
        messages = [{"role": "user", "content": "hello"}]
        system = [{"type": "text", "text": "sys"}]

        add_cache_breakpoints(messages, system)

        # Originals unchanged
        assert isinstance(messages[0]["content"], str)
        assert "cache_control" not in system[0]

    def test_empty_messages(self):
        cached_msgs, cached_sys = add_cache_breakpoints([], None)
        assert cached_msgs == []
        assert cached_sys is None

    def test_no_user_messages(self):
        messages = [
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        ]
        cached_msgs, _ = add_cache_breakpoints(messages, None)
        # Should not crash — just no marker placed
        assert len(cached_msgs) == 1

    def test_both_system_and_messages(self):
        system = [{"type": "text", "text": "sys"}]
        messages = [{"role": "user", "content": "prompt"}]

        cached_msgs, cached_sys = add_cache_breakpoints(messages, system)

        # Both should have cache_control
        assert cached_sys[0]["cache_control"] == {"type": "ephemeral"}
        assert cached_msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
