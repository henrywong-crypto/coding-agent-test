"""Tests for SessionDB — central SQLite session database."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from agent.session_db import SessionDB


@pytest.fixture
def db(tmp_path):
    """SessionDB in temp dir."""
    return SessionDB(db_path=tmp_path / "test.db")


class TestSessionDBBasic:
    def test_create_and_get(self, db):
        db.create_session("s1", cwd="/tmp/project", model="claude")
        s = db.get_session("s1")
        assert s is not None
        assert s["cwd"] == "/tmp/project"
        assert s["model"] == "claude"

    def test_get_nonexistent(self, db):
        assert db.get_session("nope") is None

    def test_update_session(self, db):
        db.create_session("s1")
        db.update_session("s1", title="My Task", last_prompt="hello")
        s = db.get_session("s1")
        assert s["title"] == "My Task"
        assert s["last_prompt"] == "hello"

    def test_end_session(self, db):
        db.create_session("s1")
        db.end_session("s1", "completed")
        s = db.get_session("s1")
        assert s["ended_reason"] == "completed"

    def test_list_sessions_order(self, db):
        import time
        db.create_session("s1", cwd="/a")
        time.sleep(0.01)
        db.create_session("s2", cwd="/b")
        time.sleep(0.01)
        db.create_session("s3", cwd="/c")
        sessions = db.list_sessions()
        assert len(sessions) == 3
        # Newest first
        assert sessions[0]["id"] == "s3"
        assert sessions[-1]["id"] == "s1"

    def test_list_sessions_limit(self, db):
        for i in range(10):
            db.create_session(f"s{i}")
        sessions = db.list_sessions(limit=3)
        assert len(sessions) == 3


class TestSessionDBResolve:
    def test_resolve_by_id_prefix(self, db):
        db.create_session("abc-123-def")
        s = db.resolve_session("abc")
        assert s is not None
        assert s["id"] == "abc-123-def"

    def test_resolve_by_title(self, db):
        db.create_session("s1")
        db.update_session("s1", title="Fix auth bug")
        s = db.resolve_session("auth bug")
        assert s is not None
        assert s["id"] == "s1"

    def test_resolve_not_found(self, db):
        assert db.resolve_session("nonexistent") is None


class TestSessionDBFTS:
    def test_index_and_search(self, db):
        db.create_session("s1")
        db.index_message("s1", "user", "How do I configure nginx?")
        db.index_message("s1", "assistant", "Edit /etc/nginx/nginx.conf")

        results = db.search_sessions("nginx")
        assert len(results) == 1
        assert results[0]["id"] == "s1"

    def test_search_no_match(self, db):
        db.create_session("s1")
        db.index_message("s1", "user", "hello world")
        results = db.search_sessions("kubernetes")
        assert len(results) == 0

    def test_search_across_sessions(self, db):
        db.create_session("s1")
        db.create_session("s2")
        db.index_message("s1", "user", "Deploy to production")
        db.index_message("s2", "user", "Production database backup")

        results = db.search_sessions("production")
        assert len(results) == 2


class TestSessionDBMigration:
    def test_migrate_from_jsonl(self, db, tmp_path):
        """Migrate existing JSONL sessions into the DB."""
        projects_dir = tmp_path / "projects"
        project_dir = projects_dir / "-test-project"
        project_dir.mkdir(parents=True)

        # Write a fake session JSONL
        session_file = project_dir / "test-sess-id.jsonl"
        entries = [
            {"type": "user", "role": "user",
             "content": [{"type": "text", "text": "hello world"}],
             "cwd": "/test/project", "sessionId": "test-sess-id"},
            {"type": "assistant", "role": "assistant",
             "content": [{"type": "text", "text": "hi there"}],
             "sessionId": "test-sess-id"},
        ]
        with open(session_file, "w") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

        count = db.migrate_from_jsonl(projects_dir)
        assert count == 1

        s = db.get_session("test-sess-id")
        assert s is not None
        assert s["message_count"] == 2
        assert s["last_prompt"] == "hello world"

        # FTS should work
        results = db.search_sessions("hello")
        assert len(results) == 1

    def test_migrate_skips_existing(self, db, tmp_path):
        """Already-indexed sessions are skipped."""
        projects_dir = tmp_path / "projects"
        project_dir = projects_dir / "-test"
        project_dir.mkdir(parents=True)

        session_file = project_dir / "existing.jsonl"
        session_file.write_text('{"type":"user","role":"user","content":"hi"}\n')

        db.create_session("existing")  # Pre-exists
        count = db.migrate_from_jsonl(projects_dir)
        assert count == 0  # Skipped
