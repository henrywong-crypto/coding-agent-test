"""Tests for config loading from ~/.claude/settings.json."""

from __future__ import annotations

import json
import os

import pytest

from agent.config import (
    DEFAULT_MAX_CONTEXT,
    DEFAULT_MODEL,
    MODEL_ALIASES,
    Settings,
    load_settings,
    resolve_model,
)


class TestResolveModel:
    def test_alias_sonnet(self):
        model, has_1m = resolve_model("sonnet")
        assert model == "claude-sonnet-4-6"
        assert not has_1m

    def test_alias_opus(self):
        model, has_1m = resolve_model("opus")
        assert model == "claude-opus-4-6"
        assert not has_1m

    def test_alias_haiku(self):
        model, has_1m = resolve_model("haiku")
        assert model == "claude-haiku-4-5-20251001"
        assert not has_1m

    def test_alias_best(self):
        model, has_1m = resolve_model("best")
        assert model == "claude-opus-4-6"
        assert not has_1m

    def test_alias_with_1m(self):
        model, has_1m = resolve_model("opus[1m]")
        assert model == "claude-opus-4-6"
        assert has_1m

    def test_alias_with_1m_case_insensitive(self):
        model, has_1m = resolve_model("sonnet[1M]")
        assert model == "claude-sonnet-4-6"
        assert has_1m

    def test_full_model_id_passthrough(self):
        model, has_1m = resolve_model("claude-sonnet-4-20250514")
        assert model == "claude-sonnet-4-20250514"
        assert not has_1m

    def test_full_model_id_with_1m(self):
        model, has_1m = resolve_model("claude-opus-4-6[1m]")
        assert model == "claude-opus-4-6"
        assert has_1m

    def test_empty_string(self):
        model, has_1m = resolve_model("")
        assert model == ""
        assert not has_1m


class TestLoadSettings:
    def test_missing_file_returns_defaults(self, tmp_path):
        settings = load_settings(tmp_path / "nonexistent.json")
        assert settings.model == DEFAULT_MODEL
        assert settings.max_context == DEFAULT_MAX_CONTEXT

    def test_loads_model(self, tmp_path):
        f = tmp_path / "settings.json"
        f.write_text(json.dumps({"model": "opus[1m]"}))

        settings = load_settings(f)
        assert settings.model == "claude-opus-4-6"
        assert settings.max_context == 1_000_000

    def test_loads_model_alias(self, tmp_path):
        f = tmp_path / "settings.json"
        f.write_text(json.dumps({"model": "haiku"}))

        settings = load_settings(f)
        assert settings.model == "claude-haiku-4-5-20251001"
        assert settings.max_context == DEFAULT_MAX_CONTEXT

    def test_injects_env_vars(self, tmp_path, monkeypatch):
        # Ensure var doesn't exist
        monkeypatch.delenv("MY_TEST_VAR_123", raising=False)

        f = tmp_path / "settings.json"
        f.write_text(json.dumps({
            "env": {"MY_TEST_VAR_123": "hello"}
        }))

        load_settings(f)
        assert os.environ.get("MY_TEST_VAR_123") == "hello"

        # Cleanup
        monkeypatch.delenv("MY_TEST_VAR_123", raising=False)

    def test_env_does_not_overwrite_existing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MY_TEST_VAR_456", "original")

        f = tmp_path / "settings.json"
        f.write_text(json.dumps({
            "env": {"MY_TEST_VAR_456": "overwritten"}
        }))

        load_settings(f)
        assert os.environ["MY_TEST_VAR_456"] == "original"

    def test_invalid_json_returns_defaults(self, tmp_path):
        f = tmp_path / "settings.json"
        f.write_text("not valid json{{{")

        settings = load_settings(f)
        assert settings.model == DEFAULT_MODEL

    def test_ignores_non_string_env_values(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MY_NUM_VAR", raising=False)

        f = tmp_path / "settings.json"
        f.write_text(json.dumps({
            "env": {"MY_NUM_VAR": 42, "VALID_VAR": "ok"}
        }))

        load_settings(f)
        assert "MY_NUM_VAR" not in os.environ
        # Clean up
        monkeypatch.delenv("VALID_VAR", raising=False)

    def test_no_model_field_returns_default(self, tmp_path):
        f = tmp_path / "settings.json"
        f.write_text(json.dumps({"env": {}}))

        settings = load_settings(f)
        assert settings.model == DEFAULT_MODEL

    def test_settings_is_frozen(self, tmp_path):
        f = tmp_path / "settings.json"
        f.write_text(json.dumps({"model": "sonnet"}))

        settings = load_settings(f)
        with pytest.raises(AttributeError):
            settings.model = "changed"  # type: ignore


class TestSettingsDataclass:
    def test_fields(self):
        s = Settings(model="test", max_context=200_000)
        assert s.model == "test"
        assert s.max_context == 200_000

    def test_frozen(self):
        s = Settings(model="test", max_context=200_000)
        with pytest.raises(AttributeError):
            s.model = "other"  # type: ignore
