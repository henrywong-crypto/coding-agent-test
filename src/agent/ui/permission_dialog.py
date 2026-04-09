"""Permission dialog — proper Textual widget framework for tool approval.

Architecture (inspired by Claude Code's permission flow):
  1. PermissionDialog: outer container with border, title, content area
  2. ToolContent: tool-specific content (command preview, file path, etc.)
  3. SelectList: interactive option selector with focus highlighting
  4. SelectItem: individual option with selected/focused states

Flow: tool call → permission check → dialog shown → user navigates →
     Enter confirms → PermissionDecision message posted → dialog removed

Keybindings: Up/Down navigate, Enter confirms, y/n/a shortcuts, Escape denies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import Static


# ---------------------------------------------------------------------------
# Tool-specific helpers
# ---------------------------------------------------------------------------

def _action_title(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Return human-readable action title based on tool type."""
    titles = {
        "bash": "Run command",
        "edit_file": "Edit file",
        "read_file": "Read file",
        "NotebookEdit": "Edit notebook",
        "WebFetch": "Fetch URL",
    }
    if tool_name in titles:
        return titles[tool_name]
    if tool_name == "write_file":
        path = tool_input.get("file_path", "")
        return "Overwrite file" if (path and os.path.exists(path)) else "Create file"
    return f"Use {tool_name}"


def _tool_summary(tool_name: str, tool_input: dict[str, Any]) -> str:
    """One-line summary of tool input for display."""
    if tool_name == "bash":
        cmd = tool_input.get("command", "")
        return cmd[:120] + ("\u2026" if len(cmd) > 120 else "")
    if tool_name in ("write_file", "edit_file", "read_file"):
        fpath = tool_input.get("file_path", "")
        try:
            return os.path.relpath(fpath)
        except ValueError:
            return fpath
    if tool_name == "WebFetch":
        return tool_input.get("url", "")
    parts = []
    for k, v in list(tool_input.items())[:2]:
        s = str(v)[:60]
        parts.append(f"{k}={s}")
    return ", ".join(parts)


def _tool_description(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Optional second line of description."""
    if tool_name == "bash":
        return tool_input.get("description", "")
    return ""


# ---------------------------------------------------------------------------
# SelectItem — individual option in the select list
# ---------------------------------------------------------------------------

class SelectItem(Static):
    """A single selectable option. Highlights when focused."""

    DEFAULT_CSS = """
    SelectItem {
        height: 1;
        padding: 0 0 0 2;
        color: $text-muted;
    }
    SelectItem.--focused {
        color: rgb(177,185,249);
        text-style: bold;
    }
    """

    focused = reactive(False)

    def __init__(self, label: str, index: int, **kwargs) -> None:
        super().__init__("", **kwargs)
        self._label = label
        self._index = index

    def on_mount(self) -> None:
        self._sync()

    def watch_focused(self, value: bool) -> None:
        self._sync()
        self.set_class(value, "--focused")

    def _sync(self) -> None:
        prefix = "\u276f " if self.focused else "  "
        self.update(f"{prefix}{self._label}")


# ---------------------------------------------------------------------------
# Options for the select list
# ---------------------------------------------------------------------------

_OPTIONS = [
    ("Yes", "yes", True, False),
    ("No", "no", False, False),
    ("Yes, and don\u2019t ask again for this tool", "always", True, True),
]


# ---------------------------------------------------------------------------
# PermissionDialog — the main container
# ---------------------------------------------------------------------------

class PermissionDialog(Vertical, can_focus=True):
    """Tool approval dialog with proper Textual widget composition.

    Uses native Textual border (no ASCII art), real child widgets for
    title/summary/options, and reactive state for focus management.
    """

    DEFAULT_CSS = """
    PermissionDialog {
        dock: bottom;
        height: auto;
        max-height: 14;
        padding: 1 2;
        margin: 0 2;
        border-top: round rgb(177,185,249);
    }

    PermissionDialog .perm-title {
        color: rgb(177,185,249);
        text-style: bold;
        height: 1;
    }

    PermissionDialog .perm-summary {
        color: $text;
        height: auto;
        max-height: 3;
    }

    PermissionDialog .perm-desc {
        color: $text-muted;
        height: 1;
    }

    PermissionDialog .perm-spacer {
        height: 1;
    }
    """

    BINDINGS = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        Binding("enter", "confirm", "Confirm", show=False),
        Binding("y", "shortcut_yes", "Yes", show=False),
        Binding("n", "shortcut_no", "No", show=False),
        Binding("a", "shortcut_always", "Always", show=False),
        Binding("escape", "shortcut_no", "Escape", show=False),
    ]

    # ── Messages ──

    @dataclass
    class PermissionDecision(Message):
        tool_use_id: str
        tool_name: str
        allowed: bool
        save_rule: bool

    # ── Init ──

    def __init__(
        self,
        *,
        tool_use_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        reason: str,
        path: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_use_id = tool_use_id
        self._tool_name = tool_name
        self._tool_input = tool_input
        self._reason = reason
        self._path = path
        self._focused_index = 0

    # ── Compose ──

    def compose(self) -> ComposeResult:
        title = _action_title(self._tool_name, self._tool_input)
        summary = _tool_summary(self._tool_name, self._tool_input)
        desc = _tool_description(self._tool_name, self._tool_input)

        yield Static(title, classes="perm-title")
        if summary:
            yield Static(summary, classes="perm-summary")
        if desc:
            yield Static(desc, classes="perm-desc")
        yield Static("", classes="perm-spacer")

        for i, (label, _val, _allowed, _save) in enumerate(_OPTIONS):
            yield SelectItem(label, i, id=f"opt-{i}")

    def on_mount(self) -> None:
        self._sync_focus()
        self.focus()

    # ── Focus management ──

    def _sync_focus(self) -> None:
        """Update which SelectItem shows the focus indicator."""
        for i in range(len(_OPTIONS)):
            try:
                item = self.query_one(f"#opt-{i}", SelectItem)
                item.focused = (i == self._focused_index)
            except Exception:
                pass

    # ── Navigation actions ──

    def action_move_up(self) -> None:
        if self._focused_index > 0:
            self._focused_index -= 1
            self._sync_focus()

    def action_move_down(self) -> None:
        if self._focused_index < len(_OPTIONS) - 1:
            self._focused_index += 1
            self._sync_focus()

    def action_confirm(self) -> None:
        """Enter: confirm the focused option."""
        _label, _val, allowed, save_rule = _OPTIONS[self._focused_index]
        self._post_decision(allowed, save_rule)

    # ── Shortcut actions ──

    def action_shortcut_yes(self) -> None:
        self._post_decision(allowed=True, save_rule=False)

    def action_shortcut_no(self) -> None:
        self._post_decision(allowed=False, save_rule=False)

    def action_shortcut_always(self) -> None:
        self._post_decision(allowed=True, save_rule=True)

    # ── Decision posting ──

    def _post_decision(self, allowed: bool, save_rule: bool) -> None:
        self.post_message(self.PermissionDecision(
            tool_use_id=self._tool_use_id,
            tool_name=self._tool_name,
            allowed=allowed,
            save_rule=save_rule,
        ))
