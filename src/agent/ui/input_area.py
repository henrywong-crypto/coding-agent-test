"""Input area widget — multiline prompt with Claude Code styling.

Features:
  - ❯ prompt prefix in Claude orange
  - Enter submits, Shift+Enter / Ctrl+J inserts newline
  - Up/Down arrows for persistent history (~/.claude/history.jsonl)
  - Slash command parsing
  - Dims when agent is running
  - Ctrl+G opens $EDITOR for external editing
  - Ctrl+S stash/restore input
  - Ctrl+_ undo last submit
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Static, TextArea

from agent.history import add_to_history, load_history


class PromptTextArea(TextArea):
    """TextArea with submit-on-Enter, history navigation, and editor support.

    History navigation is handled HERE (not in the parent) because TextArea's
    built-in cursor_up/cursor_down bindings consume Up/Down before they bubble.
    We override those actions to check cursor position first.
    """

    @dataclass
    class Submitted(Message):
        """Text was submitted."""
        text: str

    BINDINGS = [
        Binding("enter", "submit", "Submit", show=False, priority=True),
        Binding("shift+enter", "newline", "Newline", show=False, priority=True),
        Binding("ctrl+j", "newline", "Newline", show=False),
        Binding("tab", "insert_tab", "Tab", show=False, priority=True),
        Binding("ctrl+g", "external_editor", "Editor", show=False),
        Binding("ctrl+s", "stash", "Stash", show=False),
        Binding("ctrl+underscore", "undo_last", "Undo", show=False),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._stash: str = ""
        self._undo_text: str = ""
        # History state — managed here so Up/Down work correctly
        self._history: list[str] = []
        self._history_index: int = -1
        self._draft: str = ""

    def set_history(self, history: list[str]) -> None:
        """Set the history list (called by InputArea after load)."""
        self._history = history

    # ── Submit / Newline ──

    def action_submit(self) -> None:
        """Enter: submit the current text."""
        text = self.text.strip()
        if text:
            self._undo_text = text
            self.post_message(self.Submitted(text=text))

    def action_newline(self) -> None:
        """Shift+Enter or Ctrl+J: insert a newline."""
        self.insert("\n")

    def action_insert_tab(self) -> None:
        """Tab: consume the key so focus doesn't move (matches Claude Code)."""
        pass

    # ── History: override cursor_up/cursor_down ──

    def action_cursor_up(self, select: bool = False) -> None:
        """Up: navigate history when on first line, else move cursor."""
        row, _col = self.cursor_location
        if row == 0 and self._history and not select:
            # First line — navigate history
            if self._history_index == -1:
                self._draft = self.text
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            self.load_text(self._history[self._history_index])
        else:
            # Not first line — normal cursor movement
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        """Down: navigate history when on last line, else move cursor."""
        row, _col = self.cursor_location
        line_count = self.text.count("\n") + 1 if self.text else 1
        if row >= line_count - 1 and self._history_index >= 0 and not select:
            # Last line + in history mode — navigate forward
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                self.load_text(self._history[self._history_index])
            else:
                # Past end — restore draft
                self._history_index = -1
                self.load_text(self._draft)
                self._draft = ""
        else:
            # Not last line or not in history — normal cursor movement
            super().action_cursor_down(select)

    def reset_history_index(self) -> None:
        """Reset history position after submit."""
        self._history_index = -1
        self._draft = ""

    # ── Editor / Stash / Undo ──

    def action_external_editor(self) -> None:
        """Ctrl+G: open current input in $EDITOR."""
        editor = os.environ.get("EDITOR", os.environ.get("VISUAL", "vi"))
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".md", delete=False
            ) as f:
                f.write(self.text)
                tmp_path = f.name
            subprocess.run([editor, tmp_path], check=True)
            with open(tmp_path) as f:
                new_text = f.read()
            os.unlink(tmp_path)
            self.load_text(new_text)
        except Exception:
            pass

    def action_stash(self) -> None:
        """Ctrl+S: stash/restore input."""
        if self.text.strip():
            self._stash = self.text
            self.load_text("")
        elif self._stash:
            self.load_text(self._stash)
            self._stash = ""

    def action_undo_last(self) -> None:
        """Ctrl+_: restore the last submitted text."""
        if self._undo_text:
            self.load_text(self._undo_text)
            self._undo_text = ""


class InputArea(Horizontal):
    """User input with ❯ prompt — matches Claude Code's PromptInput."""

    DEFAULT_CSS = """
    InputArea {
        dock: bottom;
        height: auto;
        min-height: 1;
        max-height: 5;
        padding: 1 2;
        background: $background;
    }
    InputArea .prompt-char {
        width: 2;
        height: 1;
        color: rgb(215,119,87);
        text-style: bold;
        padding: 0;
        margin: 0;
    }
    InputArea .prompt-char-dim {
        width: 2;
        height: 1;
        color: $text-muted;
        padding: 0;
        margin: 0;
    }
    InputArea PromptTextArea {
        background: transparent;
        border: none;
        padding: 0;
        margin: 0;
        height: auto;
        min-height: 1;
        max-height: 4;
        width: 1fr;
    }
    InputArea PromptTextArea:focus {
        background: transparent;
        border: none;
    }
    """

    @dataclass
    class PromptSubmitted(Message):
        """User submitted a prompt (not a slash command)."""
        text: str

    @dataclass
    class SlashCommand(Message):
        """User entered a slash command."""
        command: str
        args: str

    SLASH_COMMANDS = frozenset({
        "quit", "clear", "model", "usage", "hooks", "reset",
        "inspector", "copy", "save", "load", "sessions", "mode",
        "help", "compact", "cost", "version", "diff", "permissions",
        "memory", "context", "tasks",
        # Phase 3 commands
        "fast", "thinking", "theme", "vim", "export",
        "commit", "review", "plan", "effort", "add-dir", "files",
        "status", "session", "rewind", "tag", "resume", "login",
        "doctor", "keybindings", "share", "stats",
        "env", "config", "agents", "feedback", "search",
        "rename",
    })

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._history: list[str] = load_history()
        self._running = False

    def compose(self) -> ComposeResult:
        yield Static("\u276f ", classes="prompt-char", id="prompt-glyph")
        yield PromptTextArea(id="prompt-input")

    def on_mount(self) -> None:
        ta = self.query_one("#prompt-input", PromptTextArea)
        ta.show_line_numbers = False
        ta.set_history(self._history)
        ta.focus()

    @property
    def value(self) -> str:
        try:
            return self.query_one("#prompt-input", PromptTextArea).text
        except Exception:
            return ""

    @value.setter
    def value(self, v: str) -> None:
        try:
            self.query_one("#prompt-input", PromptTextArea).load_text(v)
        except Exception:
            pass

    @property
    def has_focus(self) -> bool:
        try:
            return self.query_one("#prompt-input", PromptTextArea).has_focus
        except Exception:
            return False

    def focus(self, scroll_visible: bool = True) -> None:
        try:
            self.query_one("#prompt-input", PromptTextArea).focus(scroll_visible)
        except Exception:
            pass

    def set_running(self, running: bool) -> None:
        """Dim the prompt when agent is running."""
        self._running = running
        try:
            glyph = self.query_one("#prompt-glyph", Static)
            if running:
                glyph.set_classes("prompt-char-dim")
            else:
                glyph.set_classes("prompt-char")
        except Exception:
            pass

    def on_prompt_text_area_submitted(self, event: PromptTextArea.Submitted) -> None:
        """Handle submit from PromptTextArea — parse and route."""
        event.stop()
        text = event.text.strip()
        if not text:
            return

        # Clear input and reset history position
        try:
            ta = self.query_one("#prompt-input", PromptTextArea)
            ta.load_text("")
            ta.reset_history_index()
        except Exception:
            pass

        # Add to history
        self._history.append(text)
        add_to_history(text)

        # Parse slash commands
        if text.startswith("/"):
            parts = text[1:].split(None, 1)
            cmd = parts[0].lower() if parts else ""
            args = parts[1] if len(parts) > 1 else ""
            if cmd in self.SLASH_COMMANDS:
                self.post_message(self.SlashCommand(command=cmd, args=args))
                return

        self.post_message(self.PromptSubmitted(text=text))
