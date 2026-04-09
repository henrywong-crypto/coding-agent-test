"""CLAUDE.md memory system — load project instructions from CLAUDE.md files.

Matches Claude Code's behavior: scans for CLAUDE.md files in the project
directory hierarchy and appends them to the system prompt.
"""

from __future__ import annotations

import os
from pathlib import Path

MAX_LINES = 200
MAX_BYTES = 25_000


def find_claude_md_files(cwd: str | None = None) -> list[str]:
    """Find all CLAUDE.md files in the directory hierarchy.

    Search order (matching Claude Code):
    1. Current working directory: CLAUDE.md
    2. .claude/ directory: .claude/CLAUDE.md
    3. Parent directories up to root
    4. Home directory: ~/.claude/CLAUDE.md
    """
    if cwd is None:
        cwd = os.getcwd()

    found: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        real = os.path.realpath(path)
        if real not in seen and os.path.isfile(real):
            seen.add(real)
            found.append(real)

    # Walk up from cwd to root
    current = Path(cwd).resolve()
    while True:
        _add(str(current / "CLAUDE.md"))
        _add(str(current / ".claude" / "CLAUDE.md"))
        parent = current.parent
        if parent == current:
            break
        current = parent

    # Home directory
    home = Path.home()
    _add(str(home / ".claude" / "CLAUDE.md"))

    return found


def load_claude_md(cwd: str | None = None) -> str:
    """Load and concatenate all CLAUDE.md files.

    Returns content suitable for appending to system prompt.
    Applies truncation limits.
    """
    files = find_claude_md_files(cwd)
    if not files:
        return ""

    sections: list[str] = []
    total_bytes = 0

    for filepath in files:
        try:
            with open(filepath, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except (PermissionError, OSError):
            continue

        # Truncate per file
        if len(lines) > MAX_LINES:
            lines = lines[:MAX_LINES]
            lines.append(f"\n... (truncated at {MAX_LINES} lines)")

        content = "".join(lines)
        remaining = MAX_BYTES - total_bytes
        if remaining <= 0:
            break
        if len(content.encode("utf-8")) > remaining:
            content = content[:remaining]

        total_bytes += len(content.encode("utf-8"))

        rel_path = os.path.relpath(filepath, cwd or os.getcwd())
        sections.append(f"# From {rel_path}\n\n{content}")

    if not sections:
        return ""

    return "\n\n---\n\n".join(sections)
