"""Persistent command history — ~/.claude/history.jsonl.

Matches Claude Code's history.ts exactly:
  - JSONL file at ~/.claude/history.jsonl
  - Entry format: {display, pastedContents, timestamp (ms), project, sessionId}
  - Loaded on startup, appended after each input
  - Max 100 entries per project
  - Matches current project AND parent directories (Claude Code behavior)
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_HISTORY_ITEMS = 100
HISTORY_FILENAME = "history.jsonl"

# Session ID for this process — set by transcript module
_session_id: str = ""


def set_session_id(sid: str) -> None:
    """Set the session ID for history entries."""
    global _session_id
    _session_id = sid


def _config_dir() -> Path:
    """~/.claude (or CLAUDE_CONFIG_DIR override)."""
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))


def _history_path() -> Path:
    return _config_dir() / HISTORY_FILENAME


def _project_key() -> str:
    """Project root for history matching.

    Strategy:
    1. If git repo root differs from cwd (we're in a subdirectory), use git root
    2. Check if a parent directory has more history entries than cwd
       (handles: user runs Claude Code from parent, our app from child)
    3. Fallback: cwd
    """
    cwd = os.path.realpath(os.getcwd())

    # Try git root — only use if different from cwd (meaning we're in a subdir)
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5, cwd=cwd,
        )
        if result.returncode == 0:
            root = os.path.realpath(result.stdout.strip())
            if root and root != cwd:
                return root
    except Exception:
        pass

    # Scan history for parent directories that have entries
    path = _history_path()
    if path.exists():
        try:
            cwd_count = 0
            parent_counts: dict[str, int] = {}
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        p = data.get("project", "")
                        if p == cwd:
                            cwd_count += 1
                        elif p and cwd.startswith(p + "/"):
                            parent_counts[p] = parent_counts.get(p, 0) + 1
                    except json.JSONDecodeError:
                        continue

            # If a parent has significantly more history, use it
            if parent_counts:
                best_parent, best_count = max(parent_counts.items(), key=lambda x: x[1])
                if best_count > cwd_count:
                    return best_parent
        except OSError:
            pass

    return cwd


def load_history(project: str | None = None) -> list[str]:
    """Load history from disk, filtered to current project only.

    Matches Claude Code's getHistory() exactly:
      - Reads from ~/.claude/history.jsonl
      - Filters by EXACT project match (no parent traversal)
      - Current session entries first, then other sessions
      - Max 100 entries
      - Reads in reverse order (newest first), returns oldest-first

    Returns up to MAX_HISTORY_ITEMS display strings, oldest first.
    """
    path = _history_path()
    if not path.exists():
        return []

    proj = project or _project_key()
    current_session_entries: list[tuple[str, float]] = []
    other_session_entries: list[tuple[str, float]] = []

    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # EXACT project match — no parent directory walking
                if data.get("project") != proj:
                    continue

                display = data.get("display", "")
                if not display:
                    continue

                # Normalize timestamp to seconds
                ts = data.get("timestamp", 0)
                if ts > 1e12:
                    ts = ts / 1000

                sid = data.get("sessionId", "")
                if sid == _session_id:
                    current_session_entries.append((display, ts))
                else:
                    other_session_entries.append((display, ts))
    except OSError as exc:
        logger.warning("Failed to read history: %s", exc)
        return []

    # Current session first, then other sessions (matches Claude Code priority)
    all_entries = current_session_entries + other_session_entries

    # Sort by timestamp
    all_entries.sort(key=lambda x: x[1])

    # Deduplicate, keep last occurrence
    seen: dict[str, int] = {}
    for i, (display, _ts) in enumerate(all_entries):
        seen[display] = i
    unique = sorted(seen.items(), key=lambda x: x[1])
    result = [e for e, _ in unique]

    return result[-MAX_HISTORY_ITEMS:]


def add_to_history(display: str, project: str | None = None) -> None:
    """Append a history entry to disk — matches Claude Code format exactly."""
    if not display.strip():
        return

    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    entry: dict[str, Any] = {
        "display": display,
        "pastedContents": {},
        "timestamp": int(time.time() * 1000),  # Milliseconds — Claude Code format
        "project": project or _project_key(),
    }
    if _session_id:
        entry["sessionId"] = _session_id

    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.warning("Failed to write history: %s", exc)
