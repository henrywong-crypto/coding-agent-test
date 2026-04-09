"""In-memory task store for TaskCreate/Get/Update/List tools.

Matches Claude Code's TodoV2 system — structured task list with
dependencies, status tracking, and metadata.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    """A single task in the task list."""

    id: str
    subject: str
    description: str
    status: str = "pending"  # pending | in_progress | completed | deleted
    active_form: str = ""  # Present continuous form for spinner
    owner: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    blocks: list[str] = field(default_factory=list)  # Task IDs this blocks
    blocked_by: list[str] = field(default_factory=list)  # Task IDs blocking this


class TaskStore:
    """Thread-safe in-memory task storage.

    Shared across all task tools in a session.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._next_id = 1
        self._lock = threading.Lock()

    def create(
        self,
        subject: str,
        description: str,
        active_form: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Task:
        with self._lock:
            task_id = str(self._next_id)
            self._next_id += 1
            task = Task(
                id=task_id,
                subject=subject,
                description=description,
                active_form=active_form,
                metadata=metadata or {},
            )
            self._tasks[task_id] = task
            return task

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def update(self, task_id: str, **updates: Any) -> Task | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None

            if "status" in updates:
                status = updates["status"]
                if status == "deleted":
                    del self._tasks[task_id]
                    # Remove from other tasks' dependency lists
                    for t in self._tasks.values():
                        if task_id in t.blocks:
                            t.blocks.remove(task_id)
                        if task_id in t.blocked_by:
                            t.blocked_by.remove(task_id)
                    task.status = "deleted"
                    return task
                task.status = status

            if "subject" in updates:
                task.subject = updates["subject"]
            if "description" in updates:
                task.description = updates["description"]
            if "active_form" in updates:
                task.active_form = updates["active_form"]
            if "owner" in updates:
                task.owner = updates["owner"]
            if "metadata" in updates and isinstance(updates["metadata"], dict):
                for k, v in updates["metadata"].items():
                    if v is None:
                        task.metadata.pop(k, None)
                    else:
                        task.metadata[k] = v

            # Dependency updates
            if "add_blocks" in updates:
                for tid in updates["add_blocks"]:
                    if tid not in task.blocks:
                        task.blocks.append(tid)
                    blocked = self._tasks.get(tid)
                    if blocked and task_id not in blocked.blocked_by:
                        blocked.blocked_by.append(task_id)

            if "add_blocked_by" in updates:
                for tid in updates["add_blocked_by"]:
                    if tid not in task.blocked_by:
                        task.blocked_by.append(tid)
                    blocker = self._tasks.get(tid)
                    if blocker and task_id not in blocker.blocks:
                        blocker.blocks.append(task_id)

            return task

    def list_all(self) -> list[Task]:
        """Return all non-deleted tasks."""
        return [t for t in self._tasks.values() if t.status != "deleted"]

    def clear(self) -> None:
        with self._lock:
            self._tasks.clear()
            self._next_id = 1


# Global singleton — shared across tool instances in a session
_store = TaskStore()


def get_store() -> TaskStore:
    return _store


def reset_store() -> None:
    """Reset for testing."""
    global _store
    _store = TaskStore()
