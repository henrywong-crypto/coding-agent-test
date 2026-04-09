"""Memory tool — persistent memory across sessions.

The agent calls this proactively to save facts about the user, environment,
and conventions. The tool description in the schema guides the agent on
when and what to save — no user action needed.

Matches hermes-agent's memory tool pattern.
"""

from __future__ import annotations

from typing import Any

from agent.memory_store import MemoryStore
from agent.tools import ToolOutput, ToolSpec

MEMORY_TOOL_DESCRIPTION = (
    "Save durable information to persistent memory that survives across sessions. "
    "Memory is injected into future turns, so keep it compact and focused on facts "
    "that will still matter later.\n\n"
    "WHEN TO SAVE (do this proactively, don't wait to be asked):\n"
    "- User corrects you or says 'remember this' / 'don't do that again'\n"
    "- User shares a preference, habit, or personal detail (name, role, timezone, coding style)\n"
    "- You discover something about the environment (OS, installed tools, project structure)\n"
    "- You learn a convention, API quirk, or workflow specific to this user's setup\n"
    "- You identify a stable fact that will be useful again in future sessions\n\n"
    "PRIORITY: User preferences and corrections > environment facts > procedural knowledge. "
    "The most valuable memory prevents the user from having to repeat themselves.\n\n"
    "Do NOT save task progress, session outcomes, or temporary TODO state.\n\n"
    "TWO TARGETS:\n"
    "- 'user': who the user is — name, role, preferences, communication style, pet peeves\n"
    "- 'memory': your notes — environment facts, project conventions, tool quirks, lessons learned\n\n"
    "ACTIONS: add (new entry), replace (update existing — old_text identifies it), "
    "remove (delete — old_text identifies it).\n\n"
    "SKIP: trivial/obvious info, things easily re-discovered, raw data dumps, and temporary task state."
)

MEMORY_GUIDANCE = (
    "You have persistent memory across sessions. Save durable facts using the memory "
    "tool: user preferences, environment details, tool quirks, and stable conventions. "
    "Memory is injected into every turn, so keep it compact and focused on facts that "
    "will still matter later.\n"
    "Prioritize what reduces future user steering — the most valuable memory is one "
    "that prevents the user from having to correct or remind you again. "
    "User preferences and recurring corrections matter more than procedural task details.\n"
    "Do NOT save task progress, session outcomes, or temporary TODO state to memory."
)


class MemoryTool:
    """Tool the agent calls to read/write persistent memory."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="memory",
            description=MEMORY_TOOL_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "replace", "remove", "read"],
                        "description": "Action to perform",
                    },
                    "target": {
                        "type": "string",
                        "enum": ["memory", "user"],
                        "description": "Which memory store to target",
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to add or replace with",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Text to find for replace/remove actions",
                    },
                },
                "required": ["action", "target"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        action = input.get("action", "read")
        target = input.get("target", "memory")
        content = input.get("content", "")
        old_text = input.get("old_text", "")

        if target not in ("memory", "user"):
            return ToolOutput(content=f"Invalid target: {target}", is_error=True)

        if action == "read":
            contents = self._store.get_contents()
            return ToolOutput(content=contents.get(target, "(empty)"))

        if action == "add":
            if not content:
                return ToolOutput(content="content is required for add", is_error=True)
            result = self._store.add(target, content)
        elif action == "replace":
            if not content or not old_text:
                return ToolOutput(content="content and old_text are required for replace", is_error=True)
            result = self._store.replace(target, old_text, content)
        elif action == "remove":
            if not old_text and not content:
                return ToolOutput(content="old_text or content is required for remove", is_error=True)
            result = self._store.remove(target, old_text or content)
        else:
            return ToolOutput(content=f"Unknown action: {action}", is_error=True)

        if result.get("success"):
            return ToolOutput(content=result.get("message", "OK"))
        else:
            return ToolOutput(content=result.get("error", "Failed"), is_error=True)
