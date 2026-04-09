"""Tests for MemoryStore — file-backed persistent memory."""

from __future__ import annotations

import pytest
from agent.memory_store import MemoryStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    """MemoryStore pointing at temp dir."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    s = MemoryStore(memory_limit=200, user_limit=150)
    s.load_from_disk()
    return s


class TestMemoryStoreBasic:
    def test_empty_on_init(self, store):
        assert store.memory_entries == []
        assert store.user_entries == []

    def test_add_memory(self, store):
        result = store.add("memory", "Python developer")
        assert result["success"]
        assert len(store.memory_entries) == 1
        assert store.memory_entries[0] == "Python developer"

    def test_add_user(self, store):
        result = store.add("user", "Prefers concise answers")
        assert result["success"]
        assert len(store.user_entries) == 1

    def test_add_exceeds_limit(self, store):
        # Fill up memory (limit is 200 chars)
        store.add("memory", "x" * 180)
        result = store.add("memory", "y" * 50)
        assert not result["success"]
        assert "exceed" in result["error"].lower()

    def test_replace(self, store):
        store.add("memory", "Uses vim")
        result = store.replace("memory", "vim", "Uses neovim")
        assert result["success"]
        assert store.memory_entries[0] == "Uses neovim"

    def test_replace_not_found(self, store):
        store.add("memory", "Uses vim")
        result = store.replace("memory", "emacs", "Uses emacs")
        assert not result["success"]

    def test_remove(self, store):
        store.add("memory", "fact one")
        store.add("memory", "fact two")
        result = store.remove("memory", "fact one")
        assert result["success"]
        assert len(store.memory_entries) == 1
        assert store.memory_entries[0] == "fact two"

    def test_remove_not_found(self, store):
        result = store.remove("memory", "nonexistent")
        assert not result["success"]

    def test_persistence(self, store, tmp_path, monkeypatch):
        """Data survives reload from disk."""
        store.add("memory", "persistent fact")
        store.add("user", "user pref")

        # New store, same dir
        store2 = MemoryStore()
        store2.load_from_disk()
        assert "persistent fact" in store2.memory_entries
        assert "user pref" in store2.user_entries

    def test_get_contents(self, store):
        store.add("memory", "fact A")
        contents = store.get_contents()
        assert "fact A" in contents["memory"]

    def test_deduplication(self, store):
        store.add("memory", "dup fact")
        store.add("memory", "dup fact")
        # Reload deduplicates
        store.load_from_disk()
        assert store.memory_entries.count("dup fact") == 1


class TestMemoryStoreSystemPrompt:
    def test_empty_snapshot(self, store):
        assert store.format_for_system_prompt("memory") == ""
        assert store.format_for_system_prompt("user") == ""

    def test_snapshot_frozen(self, store):
        """Snapshot is frozen at load time — mid-session writes don't affect it."""
        store.add("memory", "fact added after load")
        # Snapshot was captured at load_from_disk(), which was empty
        assert store.format_for_system_prompt("memory") == ""

    def test_snapshot_with_data(self, store):
        store.add("memory", "env fact")
        store.load_from_disk()  # Re-snapshot
        prompt = store.format_for_system_prompt("memory")
        assert "MEMORY" in prompt
        assert "env fact" in prompt
        assert "%" in prompt  # Usage indicator
