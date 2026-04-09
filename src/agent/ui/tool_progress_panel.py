"""ToolProgressPanel — task area showing running/completed tools.

Matches Claude Code's TaskListV2:
  - Running tools: blinking ⏺ with tool name
  - Completed tools: ✓ green (success) or ✗ red (error)
  - Auto-removes completed items after 30 seconds
  - Auto-hides when empty

Positioned above the status bar, below the chat panel.
"""

from __future__ import annotations

import time

from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static

# Theme colors
CLAUDE_ORANGE = "rgb(215,119,87)"
SUCCESS_GREEN = "rgb(78,186,101)"
ERROR_RED = "rgb(255,107,128)"
DIM_TEXT = "rgb(153,153,153)"
BRIGHT_TEXT = "rgb(255,255,255)"

INDICATOR = "\u23fa"  # ⏺
RECENT_TTL = 30  # seconds before completed tools auto-expire
BLINK_INTERVAL = 0.6  # 600ms


class ToolProgressPanel(Static):
    """Shows running and recently completed tools with auto-cleanup."""

    def __init__(self, **kwargs) -> None:
        super().__init__("", **kwargs)
        self._tools_running: dict[str, str] = {}  # tool_use_id → name
        self._tools_completed: dict[str, tuple[str, float, bool]] = {}  # id → (name, time, is_error)
        self._blink_visible = True
        self._blink_timer: Timer | None = None

    def on_mount(self) -> None:
        self._blink_timer = self.set_interval(BLINK_INTERVAL, self._blink)

    def _blink(self) -> None:
        if self._tools_running:
            self._blink_visible = not self._blink_visible
            self._refresh_display()

    def tool_started(self, tool_use_id: str, name: str) -> None:
        """A tool has started executing."""
        self._tools_running[tool_use_id] = name
        self._refresh_display()

    def tool_completed(self, tool_use_id: str, name: str, is_error: bool = False) -> None:
        """A tool has finished. Schedule auto-removal after TTL."""
        self._tools_running.pop(tool_use_id, None)
        self._tools_completed[tool_use_id] = (name, time.time(), is_error)
        self._refresh_display()
        # Schedule cleanup
        self.set_timer(RECENT_TTL, lambda: self._expire(tool_use_id))

    def _expire(self, tool_use_id: str) -> None:
        """Remove a completed tool after TTL."""
        self._tools_completed.pop(tool_use_id, None)
        self._refresh_display()

    def _refresh_display(self) -> None:
        """Rebuild the display text."""
        if not self._tools_running and not self._tools_completed:
            self.remove_class("visible")
            return

        t = Text()
        first = True

        # Running tools — blinking indicator
        for tid, name in self._tools_running.items():
            if not first:
                t.append("\n")
            first = False
            char = INDICATOR if self._blink_visible else " "
            t.append(f"  {char} ", style=f"bold {CLAUDE_ORANGE}")
            t.append(name, style=f"bold {BRIGHT_TEXT}")
            t.append("  running\u2026", style=f"italic {DIM_TEXT}")

        # Recently completed tools
        now = time.time()
        for tid, (name, completed_at, is_error) in list(self._tools_completed.items()):
            elapsed = now - completed_at
            if elapsed > RECENT_TTL:
                continue
            if not first:
                t.append("\n")
            first = False
            if is_error:
                t.append("  \u2717 ", style=f"bold {ERROR_RED}")
                t.append(name, style=f"bold {ERROR_RED}")
                t.append(" error", style=f"dim {ERROR_RED}")
            else:
                t.append("  \u2713 ", style=f"bold {SUCCESS_GREEN}")
                t.append(name, style=f"bold {SUCCESS_GREEN}")

        if t.plain.strip():
            self.update(t)
            self.add_class("visible")
        else:
            self.remove_class("visible")
