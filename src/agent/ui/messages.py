"""Per-event-type Rich renderers — Claude Code visual parity.

Claude Code message flow:
  ❯ user prompt                              (user input)

  ⎿  assistant text response                 (indented under bracket)

  ⏺ tool_name                               (orange dot, tool call)
     > command preview

  ⎿  ⏺ tool_name (234 chars)               (result under bracket)
       output preview lines

  ⎿  final assistant response                (indented under bracket)

Key: Claude Code uses ⎿ (left square bracket extension) as a visual
bracket for ALL assistant/response content. Tool calls use ⏺ indicator.
"""

from __future__ import annotations

import os
from typing import Any

from rich.text import Text

# ─── Theme colors matching Claude Code dark theme ───
CLAUDE_ORANGE = "rgb(215,119,87)"
PERMISSION_BLUE = "rgb(177,185,249)"
SUCCESS_GREEN = "rgb(78,186,101)"
ERROR_RED = "rgb(255,107,128)"
WARNING_AMBER = "rgb(255,193,7)"
DIM_TEXT = "rgb(153,153,153)"
BRIGHT_TEXT = "rgb(255,255,255)"

# ─── Indicators ───
INDICATOR = "\u23fa"     # ⏺ — tool call/result indicator
RESPONSE = "\u23bf"      # ⎿ — assistant response bracket (dimmed)
MAX_RESULT_LINES = 5


def render_user_prompt(content: str) -> Text:
    """❯ user prompt — bold, with Claude orange prefix."""
    t = Text()
    t.append("\u276f ", style=f"bold {CLAUDE_ORANGE}")
    t.append(content, style=f"bold {BRIGHT_TEXT}")
    return t


def render_text_delta(text: str) -> Text:
    """Assistant streaming text — with ⎿ bracket prefix."""
    t = Text()
    t.append("  \u23bf  ", style=DIM_TEXT)
    t.append(text, style=BRIGHT_TEXT)
    return t


def render_thinking(text: str, *, collapsed: bool = True) -> Text:
    """\u2234 Thinking — collapsed by default."""
    t = Text()
    if collapsed:
        t.append("  \u2234 ", style=DIM_TEXT)
        t.append("Thinking", style=f"italic {DIM_TEXT}")
        t.append("  Ctrl+O to expand", style=DIM_TEXT)
    else:
        t.append("  \u2234 ", style=DIM_TEXT)
        t.append("Thinking\n", style=f"italic {DIM_TEXT}")
        for line in text.split("\n"):
            t.append(f"     {line}\n", style=f"italic {DIM_TEXT}")
    return t


def render_tool_call(name: str, input_data: dict[str, Any]) -> Text:
    """⏺ tool_name — orange indicator with tool details."""
    t = Text()
    t.append(f"  {INDICATOR} ", style=f"bold {CLAUDE_ORANGE}")
    t.append(name, style=f"bold {BRIGHT_TEXT}")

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

    return t


def render_tool_result(
    name: str,
    output: str,
    *,
    is_error: bool = False,
    was_truncated: bool = False,
) -> Text:
    """Tool result — with ⎿ bracket, green/red indicator."""
    t = Text()
    lines = output.split("\n")

    if is_error:
        t.append(f"  \u23bf  {INDICATOR} ", style=f"bold {ERROR_RED}")
        t.append(name, style=f"bold {ERROR_RED}")
        t.append(" error", style=ERROR_RED)
        preview = lines[:MAX_RESULT_LINES]
        for line in preview:
            t.append(f"\n       {line[:200]}", style=f"dim {ERROR_RED}")
        if len(lines) > MAX_RESULT_LINES:
            remaining = len(lines) - MAX_RESULT_LINES
            t.append(f"\n       \u2026 {remaining} more lines", style=f"dim {ERROR_RED}")
    else:
        t.append(f"  \u23bf  {INDICATOR} ", style=f"bold {SUCCESS_GREEN}")
        t.append(name, style=f"bold {SUCCESS_GREEN}")

        if len(output) > 200 or len(lines) > MAX_RESULT_LINES:
            t.append(f" ({len(output):,} chars)", style=f"dim {SUCCESS_GREEN}")
            preview = lines[:MAX_RESULT_LINES]
            for line in preview:
                t.append(f"\n       {line[:200]}", style=DIM_TEXT)
            if len(lines) > MAX_RESULT_LINES:
                remaining = len(lines) - MAX_RESULT_LINES
                t.append(f"\n       \u2026 {remaining} more lines", style=DIM_TEXT)
        else:
            for line in lines:
                if line:
                    t.append(f"\n       {line}", style=DIM_TEXT)

        if was_truncated:
            t.append(f"\n       [output truncated]", style=WARNING_AMBER)

    return t


def render_tool_result_collapsed(name: str, char_count: int) -> Text:
    """Collapsed tool result — 1-line summary after auto-hide."""
    t = Text()
    t.append(f"  \u23bf  \u2713 ", style=f"bold {SUCCESS_GREEN}")
    t.append(name, style=f"dim {SUCCESS_GREEN}")
    t.append(f" ({char_count:,} chars)", style=f"dim {DIM_TEXT}")
    return t


def render_tool_progress(data: str) -> Text:
    """Tool progress — dimmed indicator."""
    t = Text()
    t.append(f"  {INDICATOR} ", style=f"dim {CLAUDE_ORANGE}")
    t.append(data, style=f"italic {DIM_TEXT}")
    return t


def render_tool_running(name: str) -> Text:
    """Tool executing — dimmed indicator."""
    t = Text()
    t.append(f"  {INDICATOR} ", style=f"dim {CLAUDE_ORANGE}")
    t.append(name, style=f"bold {BRIGHT_TEXT}")
    t.append("  running\u2026", style=f"italic {DIM_TEXT}")
    return t


def render_error_recovery(error_type: str, attempt: int, action: str) -> Text:
    """Error recovery notification."""
    t = Text()
    t.append(f"  {INDICATOR} ", style=f"bold {WARNING_AMBER}")
    t.append(f"{error_type}: ", style=WARNING_AMBER)
    t.append(action, style=f"bold {WARNING_AMBER}")
    if attempt > 0:
        t.append(f" (attempt {attempt})", style=f"dim {WARNING_AMBER}")
    return t


def render_turn_separator(turn: int) -> Text:
    """Empty line between turns."""
    return Text("")


def render_done(reason: str, final_text: str | None = None, duration: float | None = None) -> Text:
    """Agent completion status."""
    t = Text()
    duration_str = f" ({duration:.1f}s)" if duration else ""
    if reason == "completed":
        t.append(f"  {INDICATOR} Done{duration_str}", style=f"bold {SUCCESS_GREEN}")
    elif reason == "error":
        msg = final_text or "unknown"
        if len(msg) > 200:
            msg = msg[:200] + "\u2026"
        t.append(f"  {INDICATOR} Error: {msg}", style=f"bold {ERROR_RED}")
    elif reason == "max_turns":
        t.append(f"  {INDICATOR} Stopped: max turns reached", style=f"bold {WARNING_AMBER}")
    elif reason == "interrupted":
        t.append(f"  {INDICATOR} Interrupted", style=f"bold {WARNING_AMBER}")
    elif reason == "prompt_too_long":
        t.append(f"  {INDICATOR} Error: prompt too long", style=f"bold {ERROR_RED}")
    else:
        t.append(f"  {INDICATOR} {reason}", style=f"bold {BRIGHT_TEXT}")
    return t


def render_welcome(model: str, version: str = "0.1.0") -> Text:
    """Welcome message shown on startup — matches Claude Code onboarding."""
    t = Text()
    t.append("  \u2728 ", style=f"bold {CLAUDE_ORANGE}")
    t.append("Coding Agent", style=f"bold {BRIGHT_TEXT}")
    t.append(f"  v{version}", style=DIM_TEXT)
    t.append(f"\n     Model: {model}", style=DIM_TEXT)
    t.append(f"\n     /help for commands", style=DIM_TEXT)
    t.append(" \u00b7 ", style=DIM_TEXT)
    t.append("Ctrl+C", style=f"bold {DIM_TEXT}")
    t.append(" to exit", style=DIM_TEXT)
    t.append(" \u00b7 ", style=DIM_TEXT)
    t.append("Shift+Enter", style=f"bold {DIM_TEXT}")
    t.append(" for newline", style=DIM_TEXT)
    return t


def render_compact_boundary() -> Text:
    """Visual separator shown when context is compacted."""
    t = Text()
    t.append("  \u2500\u2500\u2500 context compacted \u2500\u2500\u2500", style=f"italic {DIM_TEXT}")
    return t
