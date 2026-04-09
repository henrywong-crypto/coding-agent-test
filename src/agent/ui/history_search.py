"""History search modal — Ctrl+R reverse search through command history."""

from __future__ import annotations

from dataclasses import dataclass

from textual.app import ComposeResult
from textual.binding import Binding
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, Static

from agent.history import load_history


class HistorySearch(Widget, can_focus=True):
    """Reverse history search modal."""

    DEFAULT_CSS = """
    HistorySearch {
        dock: bottom;
        height: auto;
        max-height: 12;
        background: $surface;
        border-top: solid $accent;
        padding: 0 1;
    }
    HistorySearch .search-title {
        color: $primary;
        text-style: bold;
    }
    HistorySearch .search-item {
        height: 1;
        color: $text;
    }
    HistorySearch .search-item-selected {
        height: 1;
        background: $primary 20%;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("enter", "select", "Select", show=False),
        Binding("ctrl+r", "next_match", "Next", show=False),
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
    ]

    @dataclass
    class Selected(Message):
        text: str

    @dataclass
    class Cancelled(Message):
        pass

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._history = load_history()
        self._filtered: list[str] = list(self._history)
        self._selected_idx = 0
        self._query = ""

    def compose(self) -> ComposeResult:
        yield Static("History Search (Ctrl+R)", classes="search-title")
        yield Input(placeholder="Search history...", id="history-input")
        for i, item in enumerate(self._filtered[:8]):
            cls = "search-item-selected" if i == 0 else "search-item"
            display = item[:80] + ("..." if len(item) > 80 else "")
            yield Static(f"  {display}", id=f"hist-{i}", classes=cls)

    def on_mount(self) -> None:
        try:
            self.query_one("#history-input", Input).focus()
        except Exception:
            pass

    def on_input_changed(self, event: Input.Changed) -> None:
        self._query = event.value.lower()
        if self._query:
            self._filtered = [h for h in self._history if self._query in h.lower()]
        else:
            self._filtered = list(self._history)
        self._selected_idx = 0
        self._refresh_list()

    def _refresh_list(self) -> None:
        for widget in self.query(".search-item, .search-item-selected"):
            widget.remove()
        for i, item in enumerate(self._filtered[:8]):
            cls = "search-item-selected" if i == self._selected_idx else "search-item"
            display = item[:80] + ("..." if len(item) > 80 else "")
            self.mount(Static(f"  {display}", id=f"hist-{i}", classes=cls))

    def action_move_up(self) -> None:
        if self._selected_idx > 0:
            self._selected_idx -= 1
            self._refresh_list()

    def action_move_down(self) -> None:
        if self._selected_idx < len(self._filtered) - 1:
            self._selected_idx += 1
            self._refresh_list()

    def action_next_match(self) -> None:
        """Ctrl+R cycles to next match."""
        if self._selected_idx < len(self._filtered) - 1:
            self._selected_idx += 1
            self._refresh_list()

    def action_select(self) -> None:
        if self._filtered:
            self.post_message(self.Selected(text=self._filtered[self._selected_idx]))
        else:
            self.post_message(self.Cancelled())

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled())
