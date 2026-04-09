"""TaskUpdate tool — update task status, details, dependencies."""

from __future__ import annotations

from typing import Any

from agent.tasks import get_store
from agent.tools import ToolOutput, ToolSpec


class TaskUpdateTool:
    """Update a task in the task list."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="TaskUpdate",
            description=(
                "Use this tool to update a task in the task list.\n\n"
                "## When to Use\n"
                "- Mark tasks as completed when you have FULLY accomplished them\n"
                "- Mark tasks as deleted when no longer relevant\n"
                "- Update task details when requirements change\n"
                "- Set up dependencies between tasks\n\n"
                "IMPORTANT: ONLY mark a task as completed when you have FULLY accomplished it. "
                "If you encounter errors, keep the task as in_progress.\n\n"
                "Status workflow: pending → in_progress → completed. Use 'deleted' to permanently remove."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "taskId": {
                        "type": "string",
                        "description": "The ID of the task to update",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed", "deleted"],
                        "description": "New status for the task",
                    },
                    "subject": {
                        "type": "string",
                        "description": "New subject for the task",
                    },
                    "description": {
                        "type": "string",
                        "description": "New description for the task",
                    },
                    "activeForm": {
                        "type": "string",
                        "description": "Present continuous form shown in spinner when in_progress",
                    },
                    "owner": {
                        "type": "string",
                        "description": "New owner for the task",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Metadata keys to merge (set a key to null to delete it)",
                    },
                    "addBlocks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Task IDs that this task blocks",
                    },
                    "addBlockedBy": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Task IDs that block this task",
                    },
                },
                "required": ["taskId"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("taskId", "").strip():
            return "taskId is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        store = get_store()
        task_id = input["taskId"]

        updates: dict[str, Any] = {}
        for key in ("status", "subject", "description", "owner", "metadata"):
            if key in input:
                updates[key] = input[key]
        if "activeForm" in input:
            updates["active_form"] = input["activeForm"]
        if "addBlocks" in input:
            updates["add_blocks"] = input["addBlocks"]
        if "addBlockedBy" in input:
            updates["add_blocked_by"] = input["addBlockedBy"]

        task = store.update(task_id, **updates)
        if task is None:
            return ToolOutput(content=f"Task #{task_id} not found", is_error=True)

        return ToolOutput(content=f"Updated task #{task_id} status")
