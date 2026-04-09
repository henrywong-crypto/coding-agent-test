"""File state tracking for staleness detection.

Tracks when files were last read so that write/edit operations can detect
if the file was modified externally between read and write.

Matches Claude Code's readFileState pattern.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass


@dataclass
class ReadState:
    """Recorded state of a file after reading it."""

    path: str
    mtime: float
    size: int
    timestamp: float  # When we read it


# Module-level cache — shared across all tool instances in the process
_read_states: dict[str, ReadState] = {}


def record_read(path: str) -> None:
    """Record that we read a file. Called after successful file read."""
    resolved = os.path.realpath(os.path.expanduser(path))
    try:
        stat = os.stat(resolved)
        _read_states[resolved] = ReadState(
            path=resolved,
            mtime=stat.st_mtime,
            size=stat.st_size,
            timestamp=time.time(),
        )
    except OSError:
        pass


def check_staleness(path: str) -> str | None:
    """Check if a file has been modified since we last read it.

    Returns None if fresh (ok to write), or an error message if stale.
    """
    resolved = os.path.realpath(os.path.expanduser(path))
    state = _read_states.get(resolved)

    if state is None:
        # Never read — we can't verify freshness
        # This is fine for new file creation
        if os.path.exists(resolved):
            return (
                f"File {path} has not been read yet. "
                f"You must use the read_file tool to read this file before you can write to it. "
                f"This ensures you don't accidentally overwrite important content."
            )
        return None  # New file, ok to create

    try:
        current_stat = os.stat(resolved)
    except OSError:
        return None  # File was deleted — write will create it

    if current_stat.st_mtime > state.mtime:
        return (
            f"File {path} has been modified since read, either by the user "
            f"or by a linter. Read it again before attempting to edit it."
        )

    return None


def update_after_write(path: str) -> None:
    """Update the tracked state after a successful write."""
    record_read(path)


def clear() -> None:
    """Clear all tracked state (e.g., on session reset)."""
    _read_states.clear()
