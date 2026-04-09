"""TodoWrite tool — legacy todo list (replaced by Task* tools)."""

from __future__ import annotations

from typing import Any

from agent.tools import ToolOutput, ToolSpec


class TodoWriteTool:
    """Legacy todo list tool. Prefer TaskCreate/TaskUpdate/TaskList instead."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="TodoWrite",
            description=(
                "Legacy todo list tool. Prefer using TaskCreate, TaskUpdate, "
                "and TaskList for structured task management.\n\n"
                "This tool writes a simple list of todo items."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                                "priority": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low"],
                                },
                            },
                            "required": ["content", "status"],
                        },
                        "description": "Array of todo items",
                    },
                },
                "required": ["todos"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        todos = input.get("todos")
        if not todos or not isinstance(todos, list):
            return "todos is required and must be a list"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        from agent.tasks import get_store

        store = get_store()
        todos = input["todos"]

        created = []
        for todo in todos:
            content = todo.get("content", "")
            status = todo.get("status", "pending")
            task = store.create(subject=content, description=content)
            if status != "pending":
                store.update(task.id, status=status)
            created.append(task.id)

        return ToolOutput(
            content=f"Created {len(created)} todo items (IDs: {', '.join(created)})"
        )
