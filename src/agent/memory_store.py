"""File-backed persistent memory — MEMORY.md + USER.md.

Matches hermes-agent's MemoryStore: §-delimited entries, char limits,
atomic writes, frozen snapshot for system prompt injection.

Memory is injected once at session start and updated on disk mid-session.
The agent calls the `memory` tool proactively to save useful facts.
"""

from __future__ import annotations

import fcntl
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENTRY_DELIMITER = "\n§\n"
DEFAULT_MEMORY_LIMIT = 2200
DEFAULT_USER_LIMIT = 1375


def _config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))


def _memory_dir() -> Path:
    return _config_dir() / "agent-memory"


class MemoryStore:
    """File-backed persistent memory with frozen snapshot for system prompt."""

    def __init__(
        self,
        memory_limit: int = DEFAULT_MEMORY_LIMIT,
        user_limit: int = DEFAULT_USER_LIMIT,
    ) -> None:
        self.memory_entries: list[str] = []
        self.user_entries: list[str] = []
        self.memory_limit = memory_limit
        self.user_limit = user_limit
        # Frozen snapshot — set once at load_from_disk()
        self._snapshot: dict[str, str] = {"memory": "", "user": ""}

    # ── Load / Save ──

    def load_from_disk(self) -> None:
        """Load entries from disk, deduplicate, capture frozen snapshot."""
        mem_dir = _memory_dir()
        mem_dir.mkdir(parents=True, exist_ok=True)

        self.memory_entries = self._read_file(mem_dir / "MEMORY.md")
        self.user_entries = self._read_file(mem_dir / "USER.md")

        # Deduplicate (preserve order, keep first)
        self.memory_entries = list(dict.fromkeys(self.memory_entries))
        self.user_entries = list(dict.fromkeys(self.user_entries))

        # Capture frozen snapshot for system prompt
        self._snapshot = {
            "memory": self._render_block("memory", self.memory_entries),
            "user": self._render_block("user", self.user_entries),
        }

    def format_for_system_prompt(self, target: str) -> str:
        """Return frozen snapshot for injection into system prompt."""
        return self._snapshot.get(target, "")

    # ── Mutations ──

    def add(self, target: str, content: str) -> dict[str, Any]:
        """Add a new entry. Returns {success, message} or {success, error}."""
        entries = self._entries(target)
        limit = self._char_limit(target)

        new_entries = entries + [content]
        new_total = len(ENTRY_DELIMITER.join(new_entries))

        if new_total > limit:
            current = len(ENTRY_DELIMITER.join(entries)) if entries else 0
            return {
                "success": False,
                "error": (
                    f"Memory at {current}/{limit} chars. "
                    f"Adding ({len(content)} chars) would exceed limit. "
                    f"Replace or remove existing entries first."
                ),
            }

        entries.append(content)
        self._set_entries(target, entries)
        self._flush(target)
        return {"success": True, "message": f"Added to {target}"}

    def replace(self, target: str, old_text: str, content: str) -> dict[str, Any]:
        """Replace an entry matching old_text."""
        entries = self._entries(target)
        idx = self._find_entry(entries, old_text)
        if idx is None:
            return {"success": False, "error": f"No entry matching: {old_text[:50]}"}

        entries[idx] = content
        self._set_entries(target, entries)
        self._flush(target)
        return {"success": True, "message": f"Replaced in {target}"}

    def remove(self, target: str, old_text: str) -> dict[str, Any]:
        """Remove an entry matching old_text."""
        entries = self._entries(target)
        idx = self._find_entry(entries, old_text)
        if idx is None:
            return {"success": False, "error": f"No entry matching: {old_text[:50]}"}

        entries.pop(idx)
        self._set_entries(target, entries)
        self._flush(target)
        return {"success": True, "message": f"Removed from {target}"}

    def get_contents(self) -> dict[str, str]:
        """Return current memory and user contents for display."""
        return {
            "memory": ENTRY_DELIMITER.join(self.memory_entries) if self.memory_entries else "(empty)",
            "user": ENTRY_DELIMITER.join(self.user_entries) if self.user_entries else "(empty)",
        }

    # ── Internal ──

    def _entries(self, target: str) -> list[str]:
        return self.memory_entries if target == "memory" else self.user_entries

    def _set_entries(self, target: str, entries: list[str]) -> None:
        if target == "memory":
            self.memory_entries = entries
        else:
            self.user_entries = entries

    def _char_limit(self, target: str) -> int:
        return self.memory_limit if target == "memory" else self.user_limit

    def _find_entry(self, entries: list[str], text: str) -> int | None:
        """Find entry index by substring match."""
        text_lower = text.lower()
        for i, entry in enumerate(entries):
            if text_lower in entry.lower():
                return i
        return None

    def _flush(self, target: str) -> None:
        """Write entries to disk atomically."""
        mem_dir = _memory_dir()
        mem_dir.mkdir(parents=True, exist_ok=True)
        filename = "MEMORY.md" if target == "memory" else "USER.md"
        path = mem_dir / filename
        entries = self._entries(target)
        self._write_file(path, entries)

    def _render_block(self, target: str, entries: list[str]) -> str:
        """Render a system prompt block with header and usage indicator."""
        if not entries:
            return ""

        limit = self._char_limit(target)
        content = ENTRY_DELIMITER.join(entries)
        current = len(content)
        pct = min(100, int((current / limit) * 100)) if limit > 0 else 0

        if target == "user":
            header = f"USER PROFILE [{pct}% — {current}/{limit} chars]"
        else:
            header = f"MEMORY (your personal notes) [{pct}% — {current}/{limit} chars]"

        sep = "=" * 48
        return f"{sep}\n{header}\n{sep}\n{content}"

    # ── File I/O ──

    @staticmethod
    def _read_file(path: Path) -> list[str]:
        """Read §-delimited entries from a memory file."""
        if not path.exists():
            return []
        try:
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                return []
            return [e.strip() for e in text.split("§") if e.strip()]
        except OSError as exc:
            logger.warning("Failed to read memory file %s: %s", path, exc)
            return []

    @staticmethod
    def _write_file(path: Path, entries: list[str]) -> None:
        """Write entries atomically via temp file + os.replace()."""
        content = ENTRY_DELIMITER.join(entries) if entries else ""
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=str(path.parent), suffix=".tmp", prefix=".mem_"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, str(path))
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as exc:
            logger.warning("Failed to write memory file %s: %s", path, exc)

    @staticmethod
    @contextmanager
    def _file_lock(path: Path):
        """Acquire exclusive file lock for read-modify-write safety."""
        lock_path = path.with_suffix(path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = open(lock_path, "w")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            fd.close()
