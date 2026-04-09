"""FuzzyPicker — reusable fuzzy selection widget.

Matches Claude Code's FuzzyPicker.tsx: type to filter, arrows to navigate,
Enter to select, Escape to cancel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, Static


class FuzzyPicker(Widget, can_focus=True):
    """Fuzzy selection overlay."""

    DEFAULT_CSS = """
    FuzzyPicker {
        dock: bottom;
        height: auto;
        max-height: 16;
        background: $surface;
        border-top: solid $accent;
        padding: 0 1;
    }
    FuzzyPicker .picker-title {
        color: $primary;
        text-style: bold;
        margin-bottom: 1;
    }
    FuzzyPicker .picker-item {
        height: 1;
    }
    FuzzyPicker .picker-item-selected {
        height: 1;
        background: $primary 20%;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("enter", "select", "Select", show=False, priority=True),
        Binding("up", "move_up", "Up", show=False, priority=True),
        Binding("down", "move_down", "Down", show=False, priority=True),
    ]

    @dataclass
    class Selected(Message):
        value: str
        label: str
        picker_id: str = ""

    @dataclass
    class Cancelled(Message):
        picker_id: str = ""

    def __init__(
        self,
        items: list[tuple[str, str]],  # (value, label) pairs
        title: str = "Select",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._items = items
        self._filtered = list(items)
        self._title = title
        self._selected_idx = 0
        self._query = ""

    def compose(self) -> ComposeResult:
        yield Static(self._title, classes="picker-title")
        yield Input(placeholder="Type to filter...", id="picker-input")
        yield Vertical(id="picker-list")

    def on_mount(self) -> None:
        try:
            self.query_one("#picker-input", Input).focus()
        except Exception:
            pass
        self._refresh_list()

    def on_input_changed(self, event: Input.Changed) -> None:
        self._query = event.value.lower()
        self._filtered = [
            (v, l) for v, l in self._items
            if self._query in l.lower() or self._query in v.lower()
        ]
        self._selected_idx = 0
        self._refresh_list()

    def _refresh_list(self) -> None:
        try:
            container = self.query_one("#picker-list", Vertical)
        except Exception:
            return
        # Clear and rebuild — use remove_children to avoid async issues
        container.remove_children()
        for i, (value, label) in enumerate(self._filtered[:10]):
            cls = "picker-item-selected" if i == self._selected_idx else "picker-item"
            container.mount(Static(f"  {label}", classes=cls))

    def action_move_up(self) -> None:
        if self._selected_idx > 0:
            self._selected_idx -= 1
            self._refresh_list()

    def action_move_down(self) -> None:
        if self._selected_idx < len(self._filtered) - 1:
            self._selected_idx += 1
            self._refresh_list()

    def action_select(self) -> None:
        if self._filtered:
            value, label = self._filtered[self._selected_idx]
            self.post_message(self.Selected(value=value, label=label, picker_id=self.id or ""))
        else:
            self.post_message(self.Cancelled(picker_id=self.id or ""))

    def action_cancel(self) -> None:
        self.post_message(self.Cancelled(picker_id=self.id or ""))
