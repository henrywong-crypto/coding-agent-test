"""Context compaction — summarize old messages when context window fills.

When the conversation gets too long (prompt_too_long / 413 error), this
module summarizes older messages while keeping recent ones intact.

Like Claude Code's compact.ts: calls the model to generate a summary,
then replaces old messages with [summary_user, summary_assistant, ...recent].
"""

from __future__ import annotations

import logging
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

# How many recent messages to always keep (not compacted)
DEFAULT_KEEP_RECENT = 6

# Model to use for summarization (small/fast)
COMPACT_MODEL = "claude-haiku-4-5-20251001"

COMPACT_SYSTEM_PROMPT = """\
You are a conversation summarizer. Given a conversation between a user and \
an AI coding assistant, produce a concise summary that preserves:
- Key decisions made
- Files and code that were discussed or modified
- Errors encountered and how they were resolved
- Current state of the task

Be factual and specific. Include file paths, function names, and error messages \
when relevant. Do NOT include pleasantries or meta-commentary."""

COMPACT_USER_PROMPT = """\
Summarize the following conversation. Focus on what was done, what was decided, \
and what the current state is.

<conversation>
{conversation}
</conversation>

Provide a concise summary:"""


async def compact_messages(
    messages: list[dict[str, Any]],
    client: anthropic.AsyncAnthropic,
    *,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    model: str = COMPACT_MODEL,
) -> list[dict[str, Any]]:
    """Summarize old messages, keep recent ones.

    Returns a new messages list:
      [summary_user_msg, summary_assistant_msg, ...recent_messages]

    If the conversation is short enough, returns messages unchanged.
    If summarization fails, returns messages unchanged (graceful fallback).
    """
    if len(messages) <= keep_recent:
        return list(messages)

    old = messages[:-keep_recent]
    recent = messages[-keep_recent:]

    try:
        summary = await _generate_summary(old, client, model=model)
    except Exception as exc:
        logger.warning("Compaction failed, keeping original messages: %s", exc)
        return list(messages)

    # Build compacted history: summary pair + recent messages
    compacted = [
        {
            "role": "user",
            "content": f"[Conversation summary — {len(old)} messages compacted]\n\n{summary}",
        },
        {
            "role": "assistant",
            "content": "Understood. I have full context from our previous discussion and will continue from here.",
        },
        *recent,
    ]

    logger.info(
        "Compacted %d messages into summary (%d chars) + %d recent messages",
        len(old),
        len(summary),
        len(recent),
    )
    return compacted


async def _generate_summary(
    messages: list[dict[str, Any]],
    client: anthropic.AsyncAnthropic,
    *,
    model: str = COMPACT_MODEL,
) -> str:
    """Call the model to summarize a list of messages."""
    # Format messages into readable text
    conversation_text = _format_messages_for_summary(messages)

    response = await client.messages.create(
        model=model,
        max_tokens=2048,
        system=COMPACT_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": COMPACT_USER_PROMPT.format(conversation=conversation_text),
            }
        ],
    )

    # Extract text from response
    for block in response.content:
        if hasattr(block, "text"):
            return block.text

    return "Summary generation failed."


def _format_messages_for_summary(messages: list[dict[str, Any]]) -> str:
    """Format messages into readable text for the summarization prompt."""
    parts: list[str] = []

    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")

        if isinstance(content, str):
            parts.append(f"{role}: {content[:2000]}")
        elif isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", "")[:1000])
                    elif block.get("type") == "tool_use":
                        text_parts.append(
                            f"[tool_use: {block.get('name', '?')}]"
                        )
                    elif block.get("type") == "tool_result":
                        output = str(block.get("content", ""))[:500]
                        is_err = block.get("is_error", False)
                        prefix = "ERROR" if is_err else "result"
                        text_parts.append(f"[tool_{prefix}: {output}]")
                    elif block.get("type") == "thinking":
                        text_parts.append("[thinking]")
            if text_parts:
                parts.append(f"{role}: {' '.join(text_parts)}")

    return "\n".join(parts)
