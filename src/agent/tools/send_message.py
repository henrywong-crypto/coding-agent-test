"""SendMessage tool — send messages between agents."""

from __future__ import annotations

from typing import Any

from agent.tools import ToolOutput, ToolSpec


class SendMessageTool:
    """Send a message to another agent for multi-agent coordination."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="SendMessage",
            description=(
                "Send a message to another agent.\n\n"
                "Use this to communicate with previously spawned agents.\n"
                "The recipient agent resumes with its full context preserved.\n\n"
                "Input:\n"
                "- to: recipient agent name or ID\n"
                "- message: the message to send\n"
                "- summary: optional short summary"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "The recipient agent name or ID",
                    },
                    "message": {
                        "type": "string",
                        "description": "The message to send",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Optional short summary of the message",
                    },
                },
                "required": ["to", "message"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("to", "").strip():
            return "'to' is required"
        if not input.get("message", "").strip():
            return "'message' is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        to = input["to"]
        # In a full implementation, this would route to a named agent's inbox.
        # For now, return a stub response.
        return ToolOutput(
            content=f"Message sent to agent '{to}'. (Agent routing not yet implemented)"
        )
