"""Spinner widget — animated loading indicator.

Claude Code uses Unicode symbols (not braille), forward + reverse traversal,
colored in Claude brand orange rgb(215,119,87).
"""

from __future__ import annotations

import sys

from textual.reactive import reactive
from textual.timer import Timer
from textual.widgets import Static

# Claude Code spinner characters — platform-aware, forward + reverse
_DARWIN_CHARS = ['\u00b7', '\u2722', '\u2733', '\u2736', '\u273b', '\u273d']
_LINUX_CHARS = ['\u00b7', '\u2722', '*', '\u2736', '\u273b', '\u273d']

def _get_frames() -> list[str]:
    chars = _DARWIN_CHARS if sys.platform == 'darwin' else _LINUX_CHARS
    return chars + chars[::-1]

FRAMES = _get_frames()
INTERVAL = 0.08

# Theme colors
CLAUDE_ORANGE = "rgb(215,119,87)"
DIM_TEXT = "rgb(153,153,153)"


class Spinner(Static):
    """Animated spinner with verb text."""

    verb: reactive[str] = reactive("thinking")
    _frame: int = 0
    _timer: Timer | None = None

    def __init__(self, verb: str = "thinking", **kwargs) -> None:
        super().__init__("", **kwargs)
        self.verb = verb

    def on_mount(self) -> None:
        self.start()

    def start(self) -> None:
        if self._timer is None:
            self._timer = self.set_interval(INTERVAL, self._tick)
        self._render_frame()

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        self._frame = (self._frame + 1) % len(FRAMES)
        self._render_frame()

    def _render_frame(self) -> None:
        char = FRAMES[self._frame]
        self.update(f"[bold {CLAUDE_ORANGE}]{char}[/] [{DIM_TEXT} italic]{self.verb}\u2026[/]")

    def watch_verb(self, new_verb: str) -> None:
        self._render_frame()
