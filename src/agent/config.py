"""Load configuration from ~/.claude/settings.json.

Reuses Claude Code's settings file so the agent picks up the user's
existing API endpoint, auth token, model preferences, and env vars.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path.home() / ".claude" / "settings.json"

DEFAULT_MODEL = "claude-sonnet-4-20250514"
DEFAULT_MAX_CONTEXT = 200_000

# Claude Code model aliases → concrete model IDs
MODEL_ALIASES: dict[str, str] = {
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-6",
    "haiku": "claude-haiku-4-5-20251001",
    "best": "claude-opus-4-6",
}

# Regex to detect [1m] suffix (case-insensitive)
_1M_PATTERN = re.compile(r"\[1m\]", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Settings:
    """Parsed settings from ~/.claude/settings.json."""

    model: str  # Resolved model ID (no [1m] suffix)
    max_context: int  # 1_000_000 if [1m], else 200_000


def resolve_model(raw: str) -> tuple[str, bool]:
    """Parse a model string, resolving aliases and detecting [1m].

    Returns (model_id, has_1m_context).

    Examples:
        "opus[1m]" → ("claude-opus-4-6", True)
        "sonnet"   → ("claude-sonnet-4-6", False)
        "claude-sonnet-4-20250514" → ("claude-sonnet-4-20250514", False)
    """
    has_1m = bool(_1M_PATTERN.search(raw))
    base = _1M_PATTERN.sub("", raw).strip()

    # Resolve alias
    model_id = MODEL_ALIASES.get(base, base)

    return model_id, has_1m


def load_settings(path: Path | str | None = None) -> Settings:
    """Load settings from ~/.claude/settings.json.

    - Injects ``env`` vars into ``os.environ`` (won't overwrite existing).
    - Resolves ``model`` aliases and ``[1m]`` suffix.
    - Returns defaults if file is missing or malformed.
    """
    settings_path = Path(path) if path else SETTINGS_PATH

    raw: dict = {}
    if settings_path.exists():
        try:
            raw = json.loads(settings_path.read_text())
            logger.info("Loaded settings from %s", settings_path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read %s: %s", settings_path, exc)

    # --- Inject env vars (don't overwrite existing) ---
    env_vars = raw.get("env")
    if isinstance(env_vars, dict):
        for key, value in env_vars.items():
            if isinstance(key, str) and isinstance(value, str):
                if key not in os.environ:
                    os.environ[key] = value
                    logger.debug("Set env %s from settings", key)

    # --- Parse model ---
    model_raw = raw.get("model", "")
    if model_raw and isinstance(model_raw, str):
        model_id, has_1m = resolve_model(model_raw)
    else:
        model_id = DEFAULT_MODEL
        has_1m = False

    max_context = 1_000_000 if has_1m else DEFAULT_MAX_CONTEXT

    return Settings(model=model_id, max_context=max_context)
