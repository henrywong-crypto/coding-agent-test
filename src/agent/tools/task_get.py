"""TaskGet tool — retrieve task details by ID."""

from __future__ import annotations

import json
from typing import Any

from agent.tasks import get_store
from agent.tools import ToolOutput, ToolSpec


class TaskGetTool:
    """Retrieve a task by its ID from the task list."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="TaskGet",
            description=(
                "Use this tool to retrieve a task by its ID from the task list.\n\n"
                "## When to Use\n"
                "- When you need the full description and context before starting work\n"
                "- To understand task dependencies (what it blocks, what blocks it)\n"
                "- After being assigned a task, to get complete requirements\n\n"
                "Returns full task details: subject, description, status, blocks, blockedBy."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "taskId": {
                        "type": "string",
                        "description": "The ID of the task to retrieve",
                    },
                },
                "required": ["taskId"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("taskId", "").strip():
            return "taskId is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        store = get_store()
        task = store.get(input["taskId"])
        if task is None:
            return ToolOutput(content=f"Task #{input['taskId']} not found", is_error=True)

        # Filter blockedBy to only show non-completed tasks
        active_blocked_by = [
            tid for tid in task.blocked_by
            if (t := store.get(tid)) and t.status not in ("completed", "deleted")
        ]

        result = {
            "id": task.id,
            "subject": task.subject,
            "description": task.description,
            "status": task.status,
            "activeForm": task.active_form,
            "owner": task.owner,
            "blocks": task.blocks,
            "blockedBy": active_blocked_by,
            "metadata": task.metadata,
        }
        return ToolOutput(content=json.dumps(result, indent=2))
