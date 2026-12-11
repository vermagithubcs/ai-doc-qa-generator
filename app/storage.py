from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_initialized_db_path: Path | None = None


def _ensure_initialized(conn: sqlite3.Connection) -> None:
    global _initialized_db_path
    if _initialized_db_path == DB_PATH:
        return
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            page_count INTEGER NOT NULL DEFAULT 1,
            word_count INTEGER NOT NULL DEFAULT 0,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS qa_pairs (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            question_type TEXT NOT NULL DEFAULT 'short_answer',
            difficulty TEXT NOT NULL DEFAULT 'medium',
            options_json TEXT NOT NULL DEFAULT '[]',
            correct_option TEXT DEFAULT NULL,
            explanation TEXT NOT NULL DEFAULT '',
            source_excerpt TEXT NOT NULL DEFAULT '',
            engine TEXT NOT NULL DEFAULT 'offline-nlp',
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            engine TEXT NOT NULL DEFAULT 'offline-nlp',
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );
        """
    )
    _initialized_db_path = DB_PATH


@contextmanager
def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _ensure_initialized(conn)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        _ensure_initialized(conn)


def create_document(
    *,
    title: str,
    filename: str,
    file_type: str,
    page_count: int,
    content: str,
) -> dict[str, Any]:
    doc_id = str(uuid.uuid4())[:12]
    word_count = len(content.split())
    created_at = _utc_now()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, title, filename, file_type, page_count, word_count, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, title, filename, file_type, page_count, word_count, content, created_at),
        )

    return get_document(doc_id)  # type: ignore[return-value]


def list_documents() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                d.id,
                d.title,
                d.filename,
                d.file_type,
                d.page_count,
                d.word_count,
                d.created_at,
                (SELECT COUNT(*) FROM qa_pairs q WHERE q.document_id = d.id) AS qa_count,
                (SELECT COUNT(*) FROM chat_messages c WHERE c.document_id = d.id) AS chat_count
            FROM documents d
            ORDER BY d.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_document(doc_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return None
        doc = dict(row)
        qa_rows = conn.execute(
            "SELECT * FROM qa_pairs WHERE document_id = ? ORDER BY created_at DESC",
            (doc_id,),
        ).fetchall()
        chat_rows = conn.execute(
            "SELECT * FROM chat_messages WHERE document_id = ? ORDER BY created_at ASC",
            (doc_id,),
        ).fetchall()

    doc["qa_pairs"] = [_deserialize_qa(r) for r in qa_rows]
    doc["chat_messages"] = [_deserialize_chat(r) for r in chat_rows]
    return doc


def delete_document(doc_id: str) -> bool:
    with get_conn() as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cursor.rowcount > 0


def replace_or_append_qa_pairs(
    doc_id: str,
    items: list[dict[str, Any]],
    *,
    replace: bool = False,
) -> list[dict[str, Any]]:
    now = _utc_now()
    saved: list[dict[str, Any]] = []

    with get_conn() as conn:
        if replace:
            conn.execute("DELETE FROM qa_pairs WHERE document_id = ?", (doc_id,))

        for item in items:
            qa_id = str(uuid.uuid4())[:12]
            options_json = json.dumps(item.get("options") or [])
            conn.execute(
                """
                INSERT INTO qa_pairs (
                    id, document_id, question, answer, question_type,
                    difficulty, options_json, correct_option, explanation,
                    source_excerpt, engine, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qa_id,
                    doc_id,
                    item["question"],
                    item["answer"],
                    item.get("question_type", "short_answer"),
                    item.get("difficulty", "medium"),
                    options_json,
                    item.get("correct_option"),
                    item.get("explanation", ""),
                    item.get("source_excerpt", ""),
                    item.get("engine", "offline-nlp"),
                    now,
                ),
            )
            saved.append(
                {
                    "id": qa_id,
                    "document_id": doc_id,
                    "question": item["question"],
                    "answer": item["answer"],
                    "question_type": item.get("question_type", "short_answer"),
                    "difficulty": item.get("difficulty", "medium"),
                    "options": item.get("options") or [],
                    "correct_option": item.get("correct_option"),
                    "explanation": item.get("explanation", ""),
                    "source_excerpt": item.get("source_excerpt", ""),
                    "engine": item.get("engine", "offline-nlp"),
                    "created_at": now,
                }
            )

    return saved


def delete_qa_pair(doc_id: str, qa_id: str) -> bool:
    with get_conn() as conn:
        cursor = conn.execute(
            "DELETE FROM qa_pairs WHERE id = ? AND document_id = ?",
            (qa_id, doc_id),
        )
        return cursor.rowcount > 0


def add_chat_message(
    doc_id: str,
    role: str,
    content: str,
    *,
    sources: list[str] | None = None,
    engine: str = "offline-nlp",
) -> dict[str, Any]:
    msg_id = str(uuid.uuid4())[:12]
    now = _utc_now()
    sources_json = json.dumps(sources or [])

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (id, document_id, role, content, sources_json, engine, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (msg_id, doc_id, role, content, sources_json, engine, now),
        )

    return {
        "id": msg_id,
        "document_id": doc_id,
        "role": role,
        "content": content,
        "sources": sources or [],
        "engine": engine,
        "created_at": now,
    }


def _deserialize_qa(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["options"] = json.loads(d.pop("options_json", "[]"))
    except json.JSONDecodeError:
        d["options"] = []
    return d


def _deserialize_chat(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["sources"] = json.loads(d.pop("sources_json", "[]"))
    except json.JSONDecodeError:
        d["sources"] = []
    return d
