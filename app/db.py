"""SQLite storage layer (stdlib sqlite3).

SQLite is the default so the project runs anywhere with zero setup. The
schema is deliberately Postgres-shaped: every table is keyed by user_id,
chunks carry their embedding, and moving to Postgres + pgvector means
swapping this module for a driver-backed one and the `embedding` TEXT column
for `vector(256)` with an HNSW index — see docs/ARCHITECTURE.md.
"""
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

from .config import settings

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    source_url TEXT,
    content_type TEXT NOT NULL DEFAULT 'text',
    redactions TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id),
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks(user_id);
CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: str | None = None) -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            db_path = path or settings.database_path
            if db_path != ":memory:":
                os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
            _conn = sqlite3.connect(db_path, check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA foreign_keys = ON")
            _conn.executescript(SCHEMA)
            _conn.commit()
        return _conn


def reset_for_tests(path: str = ":memory:") -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None
    return connect(path)


def audit(user_id: int | None, action: str, detail: str = "") -> None:
    conn = connect()
    with _lock:
        conn.execute(
            "INSERT INTO audit_log (user_id, action, detail, created_at) VALUES (?, ?, ?, ?)",
            (user_id, action, detail[:500], _now()),
        )
        conn.commit()


def create_user(email: str, password_hash: str) -> int:
    conn = connect()
    with _lock:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
            (email, password_hash, _now()),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_user_by_email(email: str) -> sqlite3.Row | None:
    return connect().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()


def create_document(user_id: int, title: str, source_url: str | None,
                    content_type: str, redactions: dict) -> int:
    conn = connect()
    with _lock:
        cur = conn.execute(
            "INSERT INTO documents (user_id, title, source_url, content_type, redactions, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, title, source_url, content_type, json.dumps(redactions), _now()),
        )
        conn.commit()
        return int(cur.lastrowid)


def add_chunk(document_id: int, user_id: int, position: int, text: str,
              embedding: list[float]) -> int:
    conn = connect()
    with _lock:
        cur = conn.execute(
            "INSERT INTO chunks (document_id, user_id, position, text, embedding)"
            " VALUES (?, ?, ?, ?, ?)",
            (document_id, user_id, position, text, json.dumps(embedding)),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_documents(user_id: int) -> list[sqlite3.Row]:
    return connect().execute(
        "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count"
        " FROM documents d WHERE d.user_id = ? ORDER BY d.id DESC",
        (user_id,),
    ).fetchall()


def get_document(user_id: int, document_id: int) -> sqlite3.Row | None:
    # user_id is part of every query: another user's id simply does not exist here.
    return connect().execute(
        "SELECT * FROM documents WHERE id = ? AND user_id = ?",
        (document_id, user_id),
    ).fetchone()


def delete_document(user_id: int, document_id: int) -> bool:
    conn = connect()
    with _lock:
        cur = conn.execute(
            "DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id)
        )
        conn.commit()
        return cur.rowcount > 0


def user_chunks(user_id: int) -> list[sqlite3.Row]:
    return connect().execute(
        "SELECT c.id, c.document_id, c.position, c.text, c.embedding, d.title"
        " FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE c.user_id = ?",
        (user_id,),
    ).fetchall()


def list_audit(user_id: int, limit: int = 50) -> list[sqlite3.Row]:
    return connect().execute(
        "SELECT action, detail, created_at FROM audit_log WHERE user_id = ?"
        " ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()
