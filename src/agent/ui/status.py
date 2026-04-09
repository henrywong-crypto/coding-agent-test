"""Status bar widget — clean single-line status display.

Matches Claude Code's StatusLine style:
  model · 12.4k in · 3.2k out · $0.05 · 3/100 · default · ~/project
"""

from __future__ import annotations

import os

from rich.text import Text
from textual.widgets import Static

from agent.ui.event_log import StateSnapshot

# ─── Pricing ───
_INPUT_COST_PER_TOKEN = 3.0 / 1_000_000
_OUTPUT_COST_PER_TOKEN = 15.0 / 1_000_000

# ─── Theme colors ───
_CLAUDE_ORANGE = "rgb(215,119,87)"
_SUCCESS_GREEN = "rgb(78,186,101)"
_ERROR_RED = "rgb(255,107,128)"
_DIM = "rgb(153,153,153)"
_BRIGHT = "rgb(255,255,255)"
_CYAN = "rgb(100,200,220)"


def _format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    if n == 0:
        return "\u2014"
    return str(n)


def _estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * _INPUT_COST_PER_TOKEN
        + output_tokens * _OUTPUT_COST_PER_TOKEN
    )


def _short_cwd() -> str:
    cwd = os.getcwd()
    home = os.path.expanduser("~")
    if cwd.startswith(home):
        return "~" + cwd[len(home):]
    return cwd


class StatusBar(Static):
    """Bottom status bar — thin, informational, unobtrusive."""

    DEFAULT_CSS = """
    StatusBar {
        dock: bottom;
        height: 1;
        background: $surface;
        color: $text-muted;
        padding: 0 2;
    }
    """

    def __init__(self, max_turns: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_turns = max_turns
        self._custom_status: str = ""
        self._permission_mode: str = "default"
        self._running: bool = False
        self._fast_mode: bool = False
        self._thinking_enabled: bool = True
        self._vim_mode: bool = False
        self._session_name: str = ""
        self._snapshot = StateSnapshot.empty()

    def update_from_snapshot(self, snapshot: StateSnapshot) -> None:
        self._snapshot = snapshot
        self._refresh_display()

    def set_custom_status(self, text: str) -> None:
        self._custom_status = text
        self._refresh_display()

    def set_permission_mode(self, mode: str) -> None:
        self._permission_mode = mode
        self._refresh_display()

    def set_running(self, active: bool) -> None:
        self._running = active
        self._refresh_display()

    def set_fast_mode(self, active: bool) -> None:
        self._fast_mode = active
        self._refresh_display()

    def set_thinking_enabled(self, enabled: bool) -> None:
        self._thinking_enabled = enabled
        self._refresh_display()

    def set_vim_mode(self, active: bool) -> None:
        self._vim_mode = active
        self._refresh_display()

    def set_session_name(self, name: str) -> None:
        self._session_name = name
        self._refresh_display()

    def set_time_machine(self, active: bool) -> None:
        self._refresh_display(time_machine=active)

    def _refresh_display(self, time_machine: bool = False) -> None:
        snap = self._snapshot
        t = Text()

        if time_machine:
            t.append(" TIME MACHINE ", style="bold white on rgb(38,79,120)")
            t.append(" ")

        # Model
        model = snap.model or "\u2014"
        short_model = model.replace("claude-", "").replace("-20250514", "")
        t.append(short_model, style=f"bold {_BRIGHT}")
        t.append(" \u00b7 ", style=_DIM)

        # Running indicator
        if self._running:
            t.append("\u23fa thinking\u2026 ", style=f"bold {_CLAUDE_ORANGE}")
            t.append("\u00b7 ", style=_DIM)

        # Tokens
        t.append(f"{_format_tokens(snap.total_input_tokens)} in", style=_CYAN)
        t.append(" \u00b7 ", style=_DIM)
        t.append(f"{_format_tokens(snap.total_output_tokens)} out", style=_CYAN)
        t.append(" \u00b7 ", style=_DIM)

        # Cost
        cost = _estimate_cost(snap.total_input_tokens, snap.total_output_tokens)
        t.append(f"${cost:.2f}", style=_SUCCESS_GREEN)
        t.append(" \u00b7 ", style=_DIM)

        # Turn
        t.append(f"{snap.turn}/{self._max_turns}", style=_BRIGHT)
        t.append(" \u00b7 ", style=_DIM)

        # Permission mode
        mode_styles = {
            "default": _DIM,
            "accept_edits": "rgb(255,193,7)",
            "bypass": f"bold {_ERROR_RED}",
            "plan": "rgb(177,185,249)",
        }
        t.append(self._permission_mode, style=mode_styles.get(self._permission_mode, _DIM))

        # Fast mode
        if self._fast_mode:
            t.append(" \u00b7 ", style=_DIM)
            t.append("\u26a1fast", style="bold rgb(255,193,7)")

        # Thinking off
        if not self._thinking_enabled:
            t.append(" \u00b7 ", style=_DIM)
            t.append("thinking:off", style=_DIM)

        # Vim mode
        if self._vim_mode:
            t.append(" \u00b7 ", style=_DIM)
            t.append("VIM", style="bold rgb(177,185,249)")

        # Session name
        if self._session_name:
            t.append(" \u00b7 ", style=_DIM)
            t.append(self._session_name, style="italic rgb(177,185,249)")

        t.append(" \u00b7 ", style=_DIM)

        # CWD
        t.append(_short_cwd(), style=_DIM)

        # Custom status
        if self._custom_status:
            t.append(" \u00b7 ", style=_DIM)
            t.append(self._custom_status, style="rgb(255,193,7)")

        self.update(t)
