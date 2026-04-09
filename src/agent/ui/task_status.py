"""Background task status display."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

from agent.tasks import get_store


class BackgroundTaskStatus(Static):
    """Compact display of running background tasks."""

    DEFAULT_CSS = """
    BackgroundTaskStatus {
        dock: bottom;
        height: auto;
        max-height: 3;
        background: $surface;
        color: $text-muted;
        padding: 0 1;
        display: none;
    }
    BackgroundTaskStatus.visible {
        display: block;
    }
    """

    def refresh_tasks(self) -> None:
        """Update display from task store."""
        store = get_store()
        tasks = store.list_all()
        active = [t for t in tasks if t.status == "in_progress"]

        if not active:
            self.remove_class("visible")
            return

        t = Text()
        t.append(f"⏺ {len(active)} task{'s' if len(active) != 1 else ''} running", style="bold cyan")
        for task in active[:3]:
            verb = task.active_form or task.subject
            t.append(f"\n  ⏺ {verb}", style="dim")

        self.update(t)
        self.add_class("visible")
