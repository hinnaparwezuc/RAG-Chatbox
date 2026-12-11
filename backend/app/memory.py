"""Conversation memory.

Every message is written to SQLite, so a conversation survives a page reload, a
server restart and a new browser. Two things get read back out:

* the recent window, replayed to the model as real ``user``/``assistant`` turns
  so follow-ups like "what about the second one?" resolve;
* the full transcript, for rendering a conversation reopened later.

Ordering is by an autoincrement ``seq``, not by timestamp. Two messages written
in the same second have identical timestamps, and ordering by those put the
transcript in a random order — the assistant's reply could sort before the
question it answered. ``seq`` is insertion order and cannot tie.

A connection is opened per operation. SQLite handles that fine with WAL enabled,
and it avoids sharing one connection across the web server's thread pool.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    id          TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    id              TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    sources         TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages (conversation_id, seq);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str
    sources: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationMemory:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- conversations ---

    def create_conversation(self, title: str = "New conversation") -> Conversation:
        conversation_id = uuid.uuid4().hex
        timestamp = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at)"
                " VALUES (?, ?, ?, ?)",
                (conversation_id, title, timestamp, timestamp),
            )
        return Conversation(
            id=conversation_id,
            title=title,
            created_at=timestamp,
            updated_at=timestamp,
        )

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m"
                "   WHERE m.conversation_id = c.id) AS message_count"
                " FROM conversations c WHERE c.id = ?",
                (conversation_id,),
            ).fetchone()
        return self._to_conversation(row) if row else None

    def list_conversations(self, limit: int = 100) -> list[Conversation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m"
                "   WHERE m.conversation_id = c.id) AS message_count"
                " FROM conversations c"
                " ORDER BY c.updated_at DESC, c.seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._to_conversation(r) for r in rows]

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip()[:120] or "New conversation", _now(), conversation_id),
            )
        return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            cursor = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cursor.rowcount > 0

    # --- messages ---

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> Message:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        message_id = uuid.uuid4().hex
        timestamp = _now()
        payload = json.dumps(sources or [])
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not exists:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            conn.execute(
                "INSERT INTO messages"
                " (id, conversation_id, role, content, sources, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, conversation_id, role, content, payload, timestamp),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )
        return Message(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=timestamp,
            sources=sources or [],
        )

    def get_messages(self, conversation_id: str) -> list[Message]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq",
                (conversation_id,),
            ).fetchall()
        return [self._to_message(r) for r in rows]

    def recent_turns(self, conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
        """The last ``limit`` messages, oldest first, as model-ready dicts."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ?"
                " ORDER BY seq DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    # --- mapping ---

    @staticmethod
    def _to_conversation(row: sqlite3.Row) -> Conversation:
        return Conversation(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=dict(row).get("message_count", 0),
        )

    @staticmethod
    def _to_message(row: sqlite3.Row) -> Message:
        try:
            sources = json.loads(row["sources"])
        except (TypeError, ValueError):  # pragma: no cover - defensive
            sources = []
        return Message(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
            sources=sources,
        )
