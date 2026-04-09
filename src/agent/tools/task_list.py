"""TaskList tool — list all tasks with summary info."""

from __future__ import annotations

from typing import Any

from agent.tasks import get_store
from agent.tools import ToolOutput, ToolSpec


class TaskListTool:
    """List all tasks in the task list."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="TaskList",
            description=(
                "Use this tool to list all tasks in the task list.\n\n"
                "## When to Use\n"
                "- To see what tasks are available to work on (status: pending, not blocked)\n"
                "- To check overall progress on the project\n"
                "- To find tasks that are blocked and need dependencies resolved\n"
                "- After completing a task, to check for newly unblocked work\n\n"
                "Prefer working on tasks in ID order (lowest ID first)."
            ),
            input_schema={
                "type": "object",
                "properties": {},
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        store = get_store()
        tasks = store.list_all()

        if not tasks:
            return ToolOutput(content="No tasks in the task list.")

        lines = []
        for task in tasks:
            # Filter blockedBy to only show non-completed
            active_blocked_by = [
                tid for tid in task.blocked_by
                if (t := store.get(tid)) and t.status not in ("completed", "deleted")
            ]

            status_icon = {
                "pending": "○",
                "in_progress": "◐",
                "completed": "●",
            }.get(task.status, "?")

            blocked_str = f" (blocked by: {', '.join(active_blocked_by)})" if active_blocked_by else ""
            owner_str = f" [{task.owner}]" if task.owner else ""
            lines.append(f"#{task.id}. {status_icon} [{task.status}] {task.subject}{owner_str}{blocked_str}")

        return ToolOutput(content="\n".join(lines))
