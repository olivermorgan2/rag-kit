"""Storage contracts: SQLite registry (+FTS5) and vector store.

Implementations: store/sqlite.py (Registry), store/chroma.py (VectorStore).
Schema (PRD "Core data model"): watched_folders, documents (with deleted_at
tombstone), chunks (+ chunks_fts FTS5 mirror), collections, index_runs, settings.
"""

from __future__ import annotations

from typing import Protocol

from rag_kit.types import Chunk, ScannedFile


class Registry(Protocol):
    """SQLite-backed metadata registry. All writes for one file commit atomically."""

    # watched folders
    def add_watched_folder(self, path: str, include: str, exclude: str) -> int: ...
    def list_watched_folders(self) -> list[dict]: ...
    def remove_watched_folder(self, folder_id: int) -> list[str]:
        """Remove a root; returns doc_ids whose vectors must be deleted."""
        ...

    # documents & chunks
    def get_document_state(self) -> dict[str, tuple[str, float]]:
        """path -> (file_hash, modified_at) for change classification."""
        ...

    def upsert_document(self, f: ScannedFile, parse_status: str, parse_error: str | None,
                        chunks: list[Chunk]) -> str:
        """Replace a document and its chunks atomically; returns doc_id."""
        ...

    def tombstone_document(self, path: str) -> tuple[str, list[str]]:
        """Mark deleted; returns (doc_id, chunk_ids) for vector cleanup."""
        ...

    # collections (compatibility fingerprint)
    def get_collection_fingerprint(self) -> dict | None: ...
    def set_collection_fingerprint(self, provider: str, model: str, dimension: int,
                                   chunking: str) -> None: ...

    # keyword search
    def keyword_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """FTS5 query -> [(chunk_id, score)] best-first."""
        ...

    # runs
    def start_run(self, estimated_tokens: int) -> int: ...
    def finish_run(self, run_id: int, status: str, counts: dict, actual_tokens: int) -> None: ...
    def list_runs(self, limit: int = 20) -> list[dict]: ...


class VectorStore(Protocol):
    """Chroma-backed vector persistence."""

    def add(self, chunk_ids: list[str], vectors: list[list[float]],
            metadatas: list[dict]) -> None: ...

    def delete(self, chunk_ids: list[str]) -> None: ...

    def query(self, vector: list[float], top_k: int,
              where: dict | None = None) -> list[tuple[str, float]]:
        """-> [(chunk_id, similarity)] best-first."""
        ...
