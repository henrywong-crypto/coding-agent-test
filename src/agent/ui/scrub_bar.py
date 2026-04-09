"""Scrub bar for time machine mode.

Replaces the input area when inspecting past events.
Left/Right arrows move the cursor; displays current position.

  ◀ ●──────────────────────────────── ▶  Event 12/87  [← →] scrub
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.message import Message
from textual.widgets import Static


class ScrubBar(Static):
    """Scrub bar for navigating through events in time machine mode."""

    DEFAULT_CSS = """
    ScrubBar {
        dock: bottom;
        height: 1;
        padding: 0 2;
        display: none;
    }
    ScrubBar.visible {
        display: block;
    }
    """

    @dataclass
    class CursorMoved(Message):
        """Cursor position changed."""

        position: int

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._position: int = 0
        self._total: int = 0

    @property
    def position(self) -> int:
        return self._position

    @property
    def total(self) -> int:
        return self._total

    def set_range(self, total: int) -> None:
        """Set the total number of events."""
        self._total = max(total, 0)
        if self._position >= self._total and self._total > 0:
            self._position = self._total - 1
        self._refresh_display()

    def set_position(self, pos: int) -> None:
        """Set cursor to a specific position."""
        if self._total == 0:
            return
        self._position = max(0, min(pos, self._total - 1))
        self._refresh_display()
        self.post_message(self.CursorMoved(position=self._position))

    def on_key(self, event) -> None:
        if event.key == "left":
            if self._position > 0:
                self.set_position(self._position - 1)
            event.stop()
        elif event.key == "right":
            if self._position < self._total - 1:
                self.set_position(self._position + 1)
            event.stop()
        elif event.key == "home":
            self.set_position(0)
            event.stop()
        elif event.key == "end":
            self.set_position(self._total - 1)
            event.stop()

    def snap_to_end(self) -> None:
        """Jump to latest event (when entering time machine)."""
        if self._total > 0:
            self._position = self._total - 1
            self._refresh_display()

    def _refresh_display(self) -> None:
        if self._total == 0:
            self.update(Text("No events", style="dim"))
            return

        t = Text()
        t.append("◀ ", style="bold")

        # Draw a mini progress bar
        bar_width = 30
        if self._total > 1:
            filled = int((self._position / (self._total - 1)) * bar_width)
        else:
            filled = bar_width
        t.append("\u2500" * filled, style="bold rgb(177,185,249)")
        t.append("\u25cf", style="bold rgb(255,255,255)")
        t.append("\u2500" * (bar_width - filled), style="rgb(80,80,80)")

        t.append(" ▶  ", style="bold")
        t.append(f"Event {self._position + 1}/{self._total}", style="bold")
        t.append("  [← →] scrub  [Esc] live", style="dim")

        self.update(t)
