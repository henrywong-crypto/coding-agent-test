"""Prompt caching — add cache_control markers matching Claude Code's strategy.

Claude Code places exactly ONE cache_control marker per request:
  - System prompt: first block gets {"type": "ephemeral"}
  - Messages: last content block of last user message gets {"type": "ephemeral"}
  - Tools: optional cache marker appended

This enables Anthropic's prompt caching to reuse the cached prefix
(system prompt + earlier messages) across turns, saving tokens and latency.
"""

from __future__ import annotations

import copy
from typing import Any

CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}


def add_cache_breakpoints(
    messages: list[dict[str, Any]],
    system_blocks: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Add cache_control markers to messages and system prompt.

    Rules (matching Claude Code):
      1. System prompt: first block gets cache_control
      2. Messages: last content block of last user message gets cache_control
      3. Only ONE message-level cache marker per request

    Returns:
        (cached_messages, cached_system_blocks) — deep copies with markers added.
        Originals are not mutated.
    """
    # Deep copy to avoid mutating originals
    cached_messages = copy.deepcopy(messages)
    cached_system = copy.deepcopy(system_blocks) if system_blocks else None

    # --- System prompt: mark first block ---
    if cached_system and len(cached_system) > 0:
        cached_system[0]["cache_control"] = CACHE_CONTROL_EPHEMERAL

    # --- Messages: mark last content block of last user message ---
    _mark_last_user_message(cached_messages)

    return cached_messages, cached_system


def _mark_last_user_message(messages: list[dict[str, Any]]) -> None:
    """Find the last user message and add cache_control to its last content block."""
    # Walk backwards to find last user message
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") != "user":
            continue

        content = msg.get("content")
        if content is None:
            continue

        # String content → convert to block format for cache marker
        if isinstance(content, str):
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": CACHE_CONTROL_EPHEMERAL}
            ]
            return

        # List content → mark last block
        if isinstance(content, list) and len(content) > 0:
            content[-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL
            return

        # No content to mark
        return


def build_system_blocks(system_prompt: str) -> list[dict[str, Any]]:
    """Convert a system prompt string to the block format the API expects.

    The Anthropic API accepts system as either a string or a list of
    TextBlockParam dicts. We use the block format to support cache_control.
    """
    if not system_prompt:
        return []
    return [{"type": "text", "text": system_prompt}]
