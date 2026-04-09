"""Transcript modal — full conversation viewer (Ctrl+O in Claude Code)."""

from __future__ import annotations

from rich.text import Text
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Static

from agent.events import (
    AgentDone,
    ErrorRecovery,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolResult,
)
from agent.ui.event_log import EventLog, EventRecord


class TranscriptModal(Widget, can_focus=True):
    """Full conversation transcript viewer."""

    DEFAULT_CSS = """
    TranscriptModal {
        dock: bottom;
        height: 100%;
        background: $background;
        padding: 1 2;
        display: none;
    }
    TranscriptModal.visible {
        display: block;
    }
    TranscriptModal .transcript-title {
        color: $primary;
        text-style: bold;
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("ctrl+o", "close", "Close", show=False),
    ]

    def __init__(self, event_log: EventLog, **kwargs) -> None:
        super().__init__(**kwargs)
        self._event_log = event_log
        self._show_all = False

    def compose(self):
        yield Static("Transcript (q to close, Ctrl+E to toggle details)", classes="transcript-title")
        yield VerticalScroll(id="transcript-scroll")

    def refresh_content(self) -> None:
        """Re-render the transcript from the event log."""
        try:
            scroll = self.query_one("#transcript-scroll", VerticalScroll)
        except Exception:
            return

        # Clear existing content
        for child in scroll.children:
            child.remove()

        records = self._event_log.all()
        for record in records:
            event = record.event
            line = self._event_to_line(event)
            if line:
                scroll.mount(Static(line))

    def _event_to_line(self, event) -> Text | None:
        if isinstance(event, TextDelta):
            t = Text()
            t.append(event.text)
            return t
        elif isinstance(event, ThinkingDelta):
            if not self._show_all:
                return None
            t = Text()
            t.append("∴ ", style="dim")
            t.append(event.text[:200], style="dim italic")
            return t
        elif isinstance(event, ToolCallStart):
            t = Text()
            t.append("⏺ ", style="bold cyan")
            t.append(event.name, style="bold")
            return t
        elif isinstance(event, ToolResult):
            t = Text()
            style = "bold red" if event.is_error else "bold green"
            t.append("⏺ ", style=style)
            t.append(event.name, style=style)
            if self._show_all:
                t.append(f"\n  {event.output[:200]}", style="dim")
            return t
        elif isinstance(event, AgentDone):
            t = Text()
            t.append(f"⏺ {event.reason}", style="bold green" if event.reason == "completed" else "bold yellow")
            return t
        return None

    def action_close(self) -> None:
        self.remove_class("visible")
