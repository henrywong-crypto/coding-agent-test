"""TaskCreate tool — create structured tasks for tracking."""

from __future__ import annotations

import json
from typing import Any

from agent.tasks import get_store
from agent.tools import ToolOutput, ToolSpec


class TaskCreateTool:
    """Create a new task in the session task list."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="TaskCreate",
            description=(
                "Use this tool to create a structured task list for your current coding session. "
                "This helps you track progress, organize complex tasks, and demonstrate thoroughness to the user.\n\n"
                "## When to Use This Tool\n"
                "- Complex multi-step tasks (3+ steps)\n"
                "- Non-trivial and complex tasks\n"
                "- Plan mode\n"
                "- User explicitly requests todo list\n"
                "- User provides multiple tasks\n\n"
                "## When NOT to Use\n"
                "- Single, straightforward task\n"
                "- Task can be completed in less than 3 trivial steps\n\n"
                "All tasks are created with status `pending`."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "A brief, actionable title in imperative form (e.g., 'Fix authentication bug')",
                    },
                    "description": {
                        "type": "string",
                        "description": "What needs to be done",
                    },
                    "activeForm": {
                        "type": "string",
                        "description": "Present continuous form shown in spinner when in_progress (e.g., 'Running tests')",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Arbitrary metadata to attach to the task",
                    },
                },
                "required": ["subject", "description"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("subject", "").strip():
            return "subject is required"
        if not input.get("description", "").strip():
            return "description is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        store = get_store()
        task = store.create(
            subject=input["subject"],
            description=input["description"],
            active_form=input.get("activeForm", ""),
            metadata=input.get("metadata"),
        )
        return ToolOutput(content=f"Task #{task.id} created successfully: {task.subject}")
