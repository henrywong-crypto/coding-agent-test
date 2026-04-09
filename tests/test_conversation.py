"""Tests for ConversationEngine."""

from __future__ import annotations

import json

import pytest

from agent.conversation import ConversationEngine
from agent.tools.registry import ToolRegistry


class TestConversationEngineInit:
    def test_default_fields(self):
        e = ConversationEngine(system_prompt="test")
        assert e.messages == []
        assert e.total_input_tokens == 0
        assert e.total_output_tokens == 0
        assert e.turn == 0
        assert e.system_prompt == "test"

    def test_custom_model(self):
        e = ConversationEngine(model="claude-opus-4-6")
        assert e.model == "claude-opus-4-6"


class TestConversationEngineReset:
    def test_reset_clears_state(self):
        e = ConversationEngine(system_prompt="test")
        e.messages = [{"role": "user", "content": "hello"}]
        e.total_input_tokens = 5000
        e.total_output_tokens = 2000
        e.turn = 3

        e.reset()
        assert e.messages == []
        assert e.total_input_tokens == 0
        assert e.total_output_tokens == 0
        assert e.turn == 0

    def test_reset_preserves_config(self):
        e = ConversationEngine(system_prompt="test", model="opus", max_turns=50)
        e.messages = [{"role": "user", "content": "x"}]
        e.reset()
        assert e.system_prompt == "test"
        assert e.model == "opus"
        assert e.max_turns == 50


class TestConversationEngineSnapshot:
    def test_snapshot_returns_agent_state(self):
        from agent.state import AgentState

        e = ConversationEngine(system_prompt="test", model="sonnet")
        e.messages = [{"role": "user", "content": "hi"}]
        e.turn = 2
        e.total_input_tokens = 1000

        snap = e.snapshot()
        assert isinstance(snap, AgentState)
        assert snap.system_prompt == "test"
        assert snap.model == "sonnet"
        assert snap.turn == 2
        assert snap.total_input_tokens == 1000
        assert len(snap.messages) == 1


class TestConversationEnginePersistence:
    def test_save_and_load(self, tmp_path):
        e = ConversationEngine(
            system_prompt="sys prompt",
            model="test-model",
            max_turns=50,
        )
        e.messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "text", "text": "hi back"}]},
        ]
        e.total_input_tokens = 1234
        e.total_output_tokens = 567
        e.turn = 1

        e.save("test-session", directory=tmp_path)

        loaded = ConversationEngine.load("test-session", directory=tmp_path)
        assert loaded.model == "test-model"
        assert loaded.system_prompt == "sys prompt"
        assert loaded.max_turns == 50
        assert loaded.total_input_tokens == 1234
        assert loaded.total_output_tokens == 567
        assert loaded.turn == 1
        assert len(loaded.messages) == 2
        assert loaded.messages[0]["role"] == "user"

    def test_save_creates_json_file(self, tmp_path):
        e = ConversationEngine(system_prompt="test")
        path = e.save("my-session", directory=tmp_path)
        assert path.exists()
        assert path.suffix == ".json"

        data = json.loads(path.read_text())
        assert data["version"] == 1
        assert "created_at" in data
        assert "updated_at" in data

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ConversationEngine.load("nonexistent", directory=tmp_path)

    def test_list_sessions_empty(self, tmp_path):
        assert ConversationEngine.list_sessions(directory=tmp_path) == []

    def test_list_sessions(self, tmp_path):
        e = ConversationEngine(system_prompt="test")
        e.save("alpha", directory=tmp_path)
        e.save("beta", directory=tmp_path)

        names = ConversationEngine.list_sessions(directory=tmp_path)
        assert names == ["alpha", "beta"]

    def test_save_overwrite(self, tmp_path):
        e = ConversationEngine(system_prompt="test")
        e.messages = [{"role": "user", "content": "v1"}]
        e.save("session", directory=tmp_path)

        e.messages = [{"role": "user", "content": "v2"}]
        e.save("session", directory=tmp_path)

        loaded = ConversationEngine.load("session", directory=tmp_path)
        assert loaded.messages[0]["content"] == "v2"

    def test_load_preserves_tools_and_hooks(self, tmp_path):
        tools = ToolRegistry()
        e = ConversationEngine(system_prompt="test", tools=tools)
        e.save("s", directory=tmp_path)

        loaded = ConversationEngine.load("s", directory=tmp_path, tools=tools)
        assert loaded.tools is tools
