"""ToolCallBlock — animated tool call indicator with lifecycle states.

Matches Claude Code's ToolUseLoader behavior:
  - Running: ⏺ blinks at 600ms interval (synchronized)
  - Success: ✓ in green
  - Error:   ✗ in red

The indicator toggles between visible and invisible (space) while
the tool is executing, creating a blink effect identical to Claude Code's
useBlink hook.
"""

from __future__ import annotations

import os
from typing import Any

from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static

# Theme colors (same as messages.py)
CLAUDE_ORANGE = "rgb(215,119,87)"
SUCCESS_GREEN = "rgb(78,186,101)"
ERROR_RED = "rgb(255,107,128)"
DIM_TEXT = "rgb(153,153,153)"
BRIGHT_TEXT = "rgb(255,255,255)"

INDICATOR = "\u23fa"  # ⏺
BLINK_INTERVAL = 0.6  # 600ms — matches Claude Code's useBlink


class ToolCallBlock(Static):
    """Tool call line with blinking indicator while running.

    Lifecycle:
      mount → blink timer starts → indicator toggles every 600ms
      resolve(is_error) → timer stops → shows ✓ green or ✗ red
    """

    def __init__(
        self,
        tool_use_id: str,
        name: str,
        input_data: dict[str, Any],
        **kwargs,
    ) -> None:
        super().__init__("", **kwargs)
        self._tool_use_id = tool_use_id
        self._name = name
        self._input_data = input_data
        self._resolved = False
        self._is_error = False
        self._blink_visible = True
        self._blink_timer: Timer | None = None

    def on_mount(self) -> None:
        self._blink_timer = self.set_interval(BLINK_INTERVAL, self._blink)
        self._render_content()

    def _blink(self) -> None:
        if self._resolved:
            return
        self._blink_visible = not self._blink_visible
        self._render_content()

    def resolve(self, is_error: bool = False) -> None:
        """Called when ToolResult arrives. Stops blink, shows final state."""
        self._resolved = True
        self._is_error = is_error
        if self._blink_timer is not None:
            self._blink_timer.stop()
            self._blink_timer = None
        self._render_content()

    def _render_content(self) -> None:
        t = Text()

        if self._resolved:
            if self._is_error:
                t.append("  \u2717 ", style=f"bold {ERROR_RED}")
                t.append(self._name, style=f"bold {ERROR_RED}")
            else:
                t.append("  \u2713 ", style=f"bold {SUCCESS_GREEN}")
                t.append(self._name, style=f"bold {SUCCESS_GREEN}")
        else:
            # Blinking: toggle between ⏺ and space
            char = INDICATOR if self._blink_visible else " "
            t.append(f"  {char} ", style=f"bold {CLAUDE_ORANGE}")
            t.append(self._name, style=f"bold {BRIGHT_TEXT}")

        # Tool details (always shown, same as render_tool_call)
        self._append_details(t)
        self.update(t)

    def _append_details(self, t: Text) -> None:
        """Append tool-specific detail lines."""
        name = self._name
        input_data = self._input_data

        if name == "bash":
            cmd = input_data.get("command", "")
            if cmd:
                display = cmd[:120] + ("\u2026" if len(cmd) > 120 else "")
                t.append(f"\n     > {display}", style=DIM_TEXT)
            desc = input_data.get("description", "")
            if desc:
                t.append(f"\n     {desc}", style=DIM_TEXT)
        elif name in ("read_file", "write_file", "edit_file"):
            path = input_data.get("file_path", "")
            if path:
                try:
                    rel = os.path.relpath(path)
                except ValueError:
                    rel = path
                t.append(f"\n     {rel}", style=DIM_TEXT)
        elif name == "grep":
            pattern = input_data.get("pattern", "")
            path = input_data.get("path", "")
            t.append(f'  "{pattern}"', style=DIM_TEXT)
            if path:
                t.append(f"  in {path}", style=DIM_TEXT)
        elif name == "glob":
            pattern = input_data.get("pattern", "")
            t.append(f"  {pattern}", style=DIM_TEXT)
        else:
            parts = []
            for key, val in list(input_data.items())[:3]:
                s = str(val)
                if len(s) > 60:
                    s = s[:57] + "\u2026"
                parts.append(f"{key}={s}")
            if parts:
                t.append(f"\n     {', '.join(parts)}", style=DIM_TEXT)
