"""Central session database — SQLite with FTS5.

Directory-agnostic session store. All sessions indexed in one DB at
~/.claude/agent-sessions.db, with full-text search across message content.

JSONL transcripts remain the message store (Claude Code compat).
This DB provides the global index for /resume from any directory.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Message filtering for resume
# ---------------------------------------------------------------------------

def filter_resumed_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter and validate messages for resume.

    1. Filter unresolved tool_use (no matching tool_result)
    2. Filter whitespace-only assistant messages
    3. Merge consecutive same-role messages
    4. Append sentinel assistant if last message is user
    """
    if not messages:
        return []

    # Step 1: Collect all tool_result IDs
    tool_result_ids: set[str] = set()
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_result_ids.add(block.get("tool_use_id", ""))

    # Step 2: Filter unresolved tool_use from assistant messages
    filtered = []
    for msg in messages:
        if msg.get("role") == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                clean_content = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        if block.get("id", "") in tool_result_ids:
                            clean_content.append(block)
                    else:
                        clean_content.append(block)
                if not clean_content:
                    continue
                msg = {**msg, "content": clean_content}
            # Filter whitespace-only assistant text
            if isinstance(content, list) and all(
                isinstance(b, dict) and b.get("type") == "text" and not b.get("text", "").strip()
                for b in content
            ):
                continue
        filtered.append(msg)

    if not filtered:
        return []

    # Step 3: Merge consecutive same-role messages
    valid: list[dict[str, Any]] = [filtered[0]]
    for msg in filtered[1:]:
        if msg.get("role") == valid[-1].get("role"):
            prev_content = valid[-1].get("content", [])
            new_content = msg.get("content", [])
            if isinstance(prev_content, list) and isinstance(new_content, list):
                valid[-1] = {**valid[-1], "content": prev_content + new_content}
            elif isinstance(prev_content, str) and isinstance(new_content, str):
                valid[-1] = {**valid[-1], "content": prev_content + "\n" + new_content}
            else:
                valid[-1] = msg
        else:
            valid.append(msg)

    # Step 4: Sentinel if last message is user
    if valid and valid[-1].get("role") == "user":
        valid.append({
            "role": "assistant",
            "content": [{"type": "text", "text": "[Resumed from previous session]"}],
        })

    return valid


def _config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))


def _db_path() -> Path:
    return _config_dir() / "agent-sessions.db"


class SessionDB:
    """SQLite session database with FTS5 search."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        path = Path(db_path) if db_path else _db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT DEFAULT '',
                cwd TEXT DEFAULT '',
                git_repo TEXT DEFAULT '',
                model TEXT DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                message_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                ended_reason TEXT DEFAULT '',
                last_prompt TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_updated
                ON sessions(updated_at DESC);

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, id);

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
                USING fts5(session_id, role, content);
        """)
        self._conn.commit()

    # ── Session CRUD ──

    def create_session(
        self,
        session_id: str,
        *,
        cwd: str = "",
        model: str = "",
        git_repo: str = "",
    ) -> None:
        now = time.time()
        self._conn.execute(
            """INSERT OR REPLACE INTO sessions
               (id, cwd, model, git_repo, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, cwd, model, git_repo, now, now),
        )
        self._conn.commit()

    def update_session(self, session_id: str, **kwargs: Any) -> None:
        """Update session fields. Valid keys: title, message_count, input_tokens,
        output_tokens, last_prompt, model, ended_reason."""
        allowed = {
            "title", "message_count", "input_tokens", "output_tokens",
            "last_prompt", "model", "ended_reason",
        }
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = time.time()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [session_id]
        self._conn.execute(
            f"UPDATE sessions SET {set_clause} WHERE id = ?", values
        )
        self._conn.commit()

    def end_session(self, session_id: str, reason: str = "normal") -> None:
        self.update_session(session_id, ended_reason=reason)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return dict(row) if row else None

    # ── Listing ──

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """List all sessions, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def resolve_session(self, id_or_title: str) -> dict[str, Any] | None:
        """Find session by ID prefix or title match."""
        # Try ID prefix
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id LIKE ? ORDER BY updated_at DESC LIMIT 1",
            (id_or_title + "%",),
        ).fetchone()
        if row:
            return dict(row)
        # Try title match
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE title LIKE ? ORDER BY updated_at DESC LIMIT 1",
            ("%" + id_or_title + "%",),
        ).fetchone()
        return dict(row) if row else None

    # ── Messages ──

    def append_message(self, session_id: str, role: str, content_json: str) -> None:
        """Store a message and index text in FTS."""
        now = time.time()
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content_json, now),
        )
        self._conn.commit()
        # Extract text for FTS
        text = self._extract_text(content_json)
        if text:
            self.index_message(session_id, role, text)

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Load all messages for a session as API-ready dicts."""
        import json as _json
        rows = self._conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        messages = []
        for row in rows:
            try:
                content = _json.loads(row["content"])
            except (_json.JSONDecodeError, TypeError):
                content = row["content"]
            messages.append({"role": row["role"], "content": content})
        return messages

    @staticmethod
    def _extract_text(content_json: str) -> str:
        """Extract plain text from a content JSON string for FTS indexing."""
        import json as _json
        try:
            content = _json.loads(content_json)
        except (_json.JSONDecodeError, TypeError):
            return content_json if isinstance(content_json, str) else ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            return " ".join(parts)
        return ""

    # ── FTS Search ──

    def index_message(self, session_id: str, role: str, text: str) -> None:
        """Add message text to FTS index."""
        if not text.strip():
            return
        try:
            self._conn.execute(
                "INSERT INTO messages_fts (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, text),
            )
            self._conn.commit()
        except Exception as exc:
            logger.debug("FTS index failed: %s", exc)

    def search_sessions(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Full-text search across all session messages."""
        try:
            rows = self._conn.execute(
                """SELECT DISTINCT s.*
                   FROM messages_fts f
                   JOIN sessions s ON s.id = f.session_id
                   WHERE messages_fts MATCH ?
                   ORDER BY s.updated_at DESC
                   LIMIT ?""",
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as exc:
            logger.debug("FTS search failed: %s", exc)
            return []

    # ── Migration ──

    def migrate_from_jsonl(self, projects_dir: Path | None = None) -> int:
        """Scan existing JSONL sessions and index them in the DB.

        Returns count of sessions indexed.
        """
        import json

        if projects_dir is None:
            projects_dir = _config_dir() / "projects"
        if not projects_dir.exists():
            return 0

        count = 0
        for project_dir in projects_dir.iterdir():
            if not project_dir.is_dir():
                continue
            for p in project_dir.glob("*.jsonl"):
                session_id = p.stem
                # Skip if already indexed
                if self.get_session(session_id):
                    continue

                try:
                    stat = p.stat()
                    cwd = ""
                    last_prompt = ""
                    first_prompt = ""
                    message_count = 0

                    # Create session first so messages can reference it
                    self.create_session(session_id, cwd="")

                    with open(p, encoding="utf-8", errors="replace") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                data = json.loads(line)
                            except json.JSONDecodeError:
                                continue

                            entry_type = data.get("type", "")
                            if entry_type in ("user", "assistant"):
                                message_count += 1
                                msg = data.get("message", {})
                                content = data.get("content") or msg.get("content", "")
                                role = data.get("role") or msg.get("role", "")

                                if role and content:
                                    content_json = json.dumps(content)
                                    self.append_message(session_id, role, content_json)

                                # Extract text for metadata
                                text = ""
                                if isinstance(content, str):
                                    text = content
                                elif isinstance(content, list):
                                    for block in content:
                                        if isinstance(block, dict) and block.get("type") == "text":
                                            text += block.get("text", "") + " "

                                if entry_type == "user" and role == "user" and text.strip():
                                    if not first_prompt:
                                        first_prompt = text.strip()[:80]
                                    last_prompt = text.strip()[:80]

                                if not cwd:
                                    cwd = data.get("cwd", "")

                    self.update_session(
                        session_id,
                        message_count=message_count,
                        last_prompt=last_prompt,
                        title=last_prompt or first_prompt or session_id[:12],
                    )
                    # Fix cwd and timestamps from file
                    self._conn.execute(
                        "UPDATE sessions SET cwd = ?, created_at = ?, updated_at = ? WHERE id = ?",
                        (cwd, stat.st_mtime, stat.st_mtime, session_id),
                    )
                    self._conn.commit()
                    count += 1
                except Exception as exc:
                    logger.debug("Failed to index session %s: %s", session_id, exc)

        return count

    # ── Resume ──

    def resume_session(self, session_id: str) -> dict[str, Any]:
        """Load and validate messages for resume.

        Returns dict with: messages, title, session_id.
        Raises FileNotFoundError if session not found.
        """
        session = self.get_session(session_id)
        if not session:
            raise FileNotFoundError(f"No session found: {session_id}")

        messages = self.get_messages(session_id)
        messages = filter_resumed_messages(messages)

        return {
            "messages": messages,
            "title": session.get("title", session_id[:12]),
            "session_id": session_id,
            "model": session.get("model", ""),
        }

    def close(self) -> None:
        self._conn.close()
