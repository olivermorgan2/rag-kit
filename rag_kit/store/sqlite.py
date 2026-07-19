"""SQLite metadata registry with an FTS5 mirror for keyword search.

Implements the Registry protocol from store/base.py. All writes for one file
commit atomically: upsert_document replaces the document row, its chunks, and
the FTS rows in a single transaction. Deleted files are tombstoned (deleted_at
set) rather than removed, so change classification can distinguish "seen
before, gone now" from "never seen"; a tombstoned path that reappears is
revived in place, keeping its doc_id stable.

Thread safety: one connection is shared between the FastAPI event-loop thread
and the background index-job thread, and sqlite transaction scope is
per-connection. An internal RLock therefore serializes every method, so one
thread's transaction can never be committed or rolled back by another thread's
statements interleaving with it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from rag_kit.types import Chunk, ScannedFile

_SCHEMA = """
CREATE TABLE IF NOT EXISTS watched_folders (
    folder_id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    include TEXT NOT NULL DEFAULT '',
    exclude TEXT NOT NULL DEFAULT '',
    added_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    source_root TEXT NOT NULL,
    file_type TEXT NOT NULL,
    size INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    modified_at REAL NOT NULL,
    title TEXT,
    parse_status TEXT NOT NULL,
    parse_error TEXT,
    last_indexed_at REAL,
    deleted_at REAL
);

CREATE INDEX IF NOT EXISTS idx_documents_source_root ON documents (source_root);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading TEXT,
    page INTEGER,
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL DEFAULT 0,
    end_offset INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (
    text,
    chunk_id UNINDEXED
);

CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    chunking TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    finished_at REAL,
    status TEXT NOT NULL,
    counts TEXT,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    actual_tokens INTEGER
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations (conversation_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    rewritten_query TEXT,
    citations TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages (conversation_id);
"""

# FTS5 query operators that must not pass through as bare tokens.
_FTS_OPERATORS = {"AND", "OR", "NOT", "NEAR"}

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _escape_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    Every word is wrapped in double quotes (a quoted string is always a plain
    term to FTS5), bare operator words are dropped, and all punctuation /
    syntax characters are discarded. Returns "" when nothing searchable
    remains.
    """
    terms = [t for t in _TOKEN_RE.findall(query) if t not in _FTS_OPERATORS]
    return " ".join(f'"{t}"' for t in terms)


class SqliteRegistry:
    """SQLite-backed implementation of the Registry protocol."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # The connection is shared across threads (event loop + index job);
        # self._lock serializes all access — see the module docstring.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ #
    # watched folders
    # ------------------------------------------------------------------ #

    def add_watched_folder(self, path: str, include: str, exclude: str) -> int:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO watched_folders (path, include, exclude, added_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT (path) DO UPDATE SET include = excluded.include,
                                                     exclude = excluded.exclude
                    """,
                    (path, include, exclude, time.time()),
                )
            row = self._conn.execute(
                "SELECT folder_id FROM watched_folders WHERE path = ?", (path,)
            ).fetchone()
            return int(row["folder_id"])

    def list_watched_folders(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT folder_id, path, include, exclude, added_at "
                "FROM watched_folders ORDER BY folder_id"
            ).fetchall()
        return [dict(r) for r in rows]

    def remove_watched_folder(self, folder_id: int) -> list[str]:
        """Remove a root and every document under it; returns the removed doc_ids.

        Chunk rows and FTS entries are removed here; the caller is responsible
        for vector cleanup (vector metadata carries doc_id for that purpose).
        """
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT path FROM watched_folders WHERE folder_id = ?", (folder_id,)
            ).fetchone()
            if row is None:
                return []
            root = row["path"]
            doc_rows = self._conn.execute(
                "SELECT doc_id FROM documents WHERE source_root = ?", (root,)
            ).fetchall()
            doc_ids = [r["doc_id"] for r in doc_rows]
            self._conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN "
                "(SELECT chunk_id FROM chunks WHERE doc_id IN "
                " (SELECT doc_id FROM documents WHERE source_root = ?))",
                (root,),
            )
            self._conn.execute(
                "DELETE FROM chunks WHERE doc_id IN "
                "(SELECT doc_id FROM documents WHERE source_root = ?)",
                (root,),
            )
            self._conn.execute("DELETE FROM documents WHERE source_root = ?", (root,))
            self._conn.execute("DELETE FROM watched_folders WHERE folder_id = ?", (folder_id,))
        return doc_ids

    # ------------------------------------------------------------------ #
    # documents & chunks
    # ------------------------------------------------------------------ #

    def get_document_state(self) -> dict[str, tuple[str, float]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT path, file_hash, modified_at FROM documents WHERE deleted_at IS NULL"
            ).fetchall()
        return {r["path"]: (r["file_hash"], r["modified_at"]) for r in rows}

    def resolve_doc_id(self, path: str) -> str | None:
        """doc_id of the row (live or tombstoned) for a path, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE path = ?", (str(path),)
            ).fetchone()
        return row["doc_id"] if row is not None else None

    def upsert_document(
        self,
        f: ScannedFile,
        parse_status: str,
        parse_error: str | None,
        chunks: list[Chunk],
        title: str | None = None,
        doc_id: str | None = None,
        chunk_ids: list[str] | None = None,
    ) -> str:
        """Replace a document and its chunks atomically; returns doc_id.

        Reuses (and revives) an existing row for the same path — including a
        tombstoned one — keeping doc_id stable across re-indexing. ``doc_id``
        and ``chunk_ids`` may be pre-minted by the caller (the indexer does so
        to write vectors before this commit); an existing row's doc_id always
        wins over a passed one.
        """
        if chunk_ids is not None and len(chunk_ids) != len(chunks):
            raise ValueError("chunk_ids must match chunks one-to-one")
        path = str(f.path)
        now = time.time()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE path = ?", (path,)
            ).fetchone()
            if row is not None:
                doc_id = row["doc_id"]
            elif doc_id is None:
                doc_id = str(uuid.uuid4())
            self._conn.execute(
                """
                INSERT INTO documents (doc_id, path, source_root, file_type, size, file_hash,
                                       modified_at, title, parse_status, parse_error,
                                       last_indexed_at, deleted_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT (path) DO UPDATE SET
                    source_root = excluded.source_root,
                    file_type = excluded.file_type,
                    size = excluded.size,
                    file_hash = excluded.file_hash,
                    modified_at = excluded.modified_at,
                    title = excluded.title,
                    parse_status = excluded.parse_status,
                    parse_error = excluded.parse_error,
                    last_indexed_at = excluded.last_indexed_at,
                    deleted_at = NULL
                """,
                (
                    doc_id,
                    path,
                    str(f.source_root),
                    f.file_type,
                    f.size,
                    f.file_hash,
                    f.modified_at,
                    title,
                    parse_status,
                    parse_error,
                    now,
                ),
            )
            self._conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN "
                "(SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            if chunk_ids is None:
                chunk_ids = [str(uuid.uuid4()) for _ in chunks]
            chunk_rows = [
                (
                    chunk_ids[i],
                    doc_id,
                    c.chunk_index,
                    c.heading,
                    c.page,
                    c.text,
                    c.start_offset,
                    c.end_offset,
                    c.token_count,
                )
                for i, c in enumerate(chunks)
            ]
            self._conn.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, chunk_index, heading, page, text, "
                "start_offset, end_offset, token_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                chunk_rows,
            )
            self._conn.executemany(
                "INSERT INTO chunks_fts (text, chunk_id) VALUES (?, ?)",
                [(r[5], r[0]) for r in chunk_rows],
            )
        return doc_id

    def get_chunk_ids(self, doc_id: str) -> list[str]:
        """chunk_ids currently stored for a document (for vector bookkeeping)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
            ).fetchall()
        return [r["chunk_id"] for r in rows]

    def tombstone_document(self, path: str) -> tuple[str, list[str]]:
        """Mark deleted; returns (doc_id, chunk_ids) for vector cleanup."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE path = ?", (str(path),)
            ).fetchone()
            if row is None:
                return ("", [])
            doc_id = row["doc_id"]
            chunk_ids = [
                r["chunk_id"]
                for r in self._conn.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            self._conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN "
                "(SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                "UPDATE documents SET deleted_at = ? WHERE doc_id = ?", (time.time(), doc_id)
            )
        return (doc_id, chunk_ids)

    # ------------------------------------------------------------------ #
    # collections (compatibility fingerprint)
    # ------------------------------------------------------------------ #

    def get_collection_fingerprint(self) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT provider, model, dimension, chunking FROM collections WHERE id = 1"
            ).fetchone()
        return dict(row) if row is not None else None

    def set_collection_fingerprint(
        self, provider: str, model: str, dimension: int, chunking: str
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO collections (id, provider, model, dimension, chunking) "
                "VALUES (1, ?, ?, ?, ?)",
                (provider, model, dimension, chunking),
            )

    def delete_collection(self) -> None:
        """Wipe the indexed collection in one transaction (PRD FR-10).

        Removes every document, chunk, FTS row, run record, and the
        compatibility fingerprint. Watched-folder registrations and app
        settings survive so the user can re-index later. The caller is
        responsible for resetting the vector store.
        """
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")
            self._conn.execute("DELETE FROM collections")
            self._conn.execute("DELETE FROM index_runs")

    # ------------------------------------------------------------------ #
    # settings
    # ------------------------------------------------------------------ #

    def get_setting(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row is not None else None

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ------------------------------------------------------------------ #
    # keyword search
    # ------------------------------------------------------------------ #

    def keyword_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """FTS5 query -> [(chunk_id, score)] best-first; higher score = better."""
        match = _escape_fts_query(query)
        if not match:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts "
                "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            ).fetchall()
        return [(r["chunk_id"], -float(r["rank"])) for r in rows]

    # ------------------------------------------------------------------ #
    # runs
    # ------------------------------------------------------------------ #

    def start_run(self, estimated_tokens: int) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO index_runs (started_at, status, estimated_tokens) "
                "VALUES (?, 'running', ?)",
                (time.time(), estimated_tokens),
            )
            return int(cur.lastrowid)  # type: ignore[arg-type]

    def finish_run(self, run_id: int, status: str, counts: dict, actual_tokens: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE index_runs SET finished_at = ?, status = ?, counts = ?, "
                "actual_tokens = ? WHERE run_id = ?",
                (time.time(), status, json.dumps(counts), actual_tokens, run_id),
            )

    def list_runs(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, started_at, finished_at, status, counts, estimated_tokens, "
                "actual_tokens FROM index_runs ORDER BY run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["counts"] = json.loads(d["counts"]) if d["counts"] else {}
            out.append(d)
        return out

    # ------------------------------------------------------------------ #
    # helpers used by search / web
    # ------------------------------------------------------------------ #

    def get_chunks(self, chunk_ids: list[str]) -> list[dict]:
        """Chunk rows joined with their document's path/title/etc.

        Returned in the order of chunk_ids; unknown ids are skipped.
        """
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.chunk_index, c.heading, c.page, c.text,
                       c.start_offset, c.end_offset, c.token_count,
                       d.path, d.title, d.source_root, d.file_type, d.modified_at
                FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        by_id = {r["chunk_id"]: dict(r) for r in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def counts_by_root(self) -> dict:
        """source_root -> live (non-tombstoned) document count."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_root, COUNT(*) AS n FROM documents "
                "WHERE deleted_at IS NULL GROUP BY source_root"
            ).fetchall()
        return {r["source_root"]: r["n"] for r in rows}

    def list_documents(self, status: str | None = None) -> list[dict]:
        """Live documents, optionally filtered by parse_status."""
        sql = (
            "SELECT doc_id, path, source_root, file_type, size, file_hash, modified_at, "
            "title, parse_status, parse_error, last_indexed_at "
            "FROM documents WHERE deleted_at IS NULL"
        )
        params: tuple = ()
        if status is not None:
            sql += " AND parse_status = ?"
            params = (status,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY path", params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # conversations & messages (chat persistence)
    # ------------------------------------------------------------------ #

    def create_conversation(self, title: str) -> str:
        """Insert a new conversation row; returns the new conversation_id.

        ``created_at`` and ``updated_at`` are both set to now; ``updated_at`` is
        bumped by ``add_message`` on every assistant/user insert in the same
        transaction as the message write.
        """
        conversation_id = uuid.uuid4().hex
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations (conversation_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, title, now, now),
            )
        return conversation_id

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        rewritten_query: str | None = None,
        citations: list | None = None,
        model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> str:
        """Insert one message row and bump the parent conversation's updated_at.

        ``citations`` is JSON-encoded into the TEXT column (or NULL when None);
        the bump and the insert land in the same transaction so a partially-
        written turn never leaves the conversation row pointing at stale data.
        """
        message_id = uuid.uuid4().hex
        now = time.time()
        citations_json = json.dumps(citations) if citations is not None else None
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO messages (message_id, conversation_id, role, content, "
                "rewritten_query, citations, model, prompt_tokens, completion_tokens, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    rewritten_query,
                    citations_json,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )
        return message_id

    def list_conversations(self) -> list[dict]:
        """All conversations, most-recently-touched first (updated_at DESC)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT conversation_id, title, created_at, updated_at "
                "FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT conversation_id, title, created_at, updated_at "
                "FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_messages(self, conversation_id: str) -> list[dict]:
        """All messages of one conversation, oldest first.

        ``citations`` is decoded back into a Python list via ``json.loads``;
        a NULL column (messages without citations) comes back as ``None``.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT message_id, conversation_id, role, content, rewritten_query, "
                "citations, model, prompt_tokens, completion_tokens, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d["citations"]) if d["citations"] else None
            out.append(d)
        return out

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation; the ON DELETE CASCADE on messages rows handles
        the dependent messages in the same transaction."""
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
