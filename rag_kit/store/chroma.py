"""Chroma-backed vector store (persistent local mode).

Implements the VectorStore protocol from store/base.py. Uses cosine space;
query() converts Chroma's cosine distance to a similarity (1 - distance) so
higher is always better, matching keyword_search's convention.
"""

from __future__ import annotations

from pathlib import Path

import chromadb


def _normalize_where(where: dict | None) -> dict | None:
    """Turn a flat {key: value} filter into Chroma's expected form.

    Chroma accepts a single {key: value} pair directly but requires an
    explicit $and for multiple keys. Filterable keys are whatever the indexer
    stored in metadata (file_type, source_root, doc_id, ...).
    """
    if not where:
        return None
    if len(where) == 1:
        return where
    return {"$and": [{k: v} for k, v in where.items()]}


class ChromaVectorStore:
    """Persistent Chroma collection storing one vector per chunk_id."""

    def __init__(self, persist_dir: Path, collection_name: str = "rag_kit") -> None:
        self.persist_dir = Path(persist_dir)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self, chunk_ids: list[str], vectors: list[list[float]], metadatas: list[dict]
    ) -> None:
        if not chunk_ids:
            return
        # Chroma rejects empty metadata dicts; pass None for those entries.
        metas: list[dict | None] = [m if m else None for m in metadatas]
        self._collection.upsert(
            ids=chunk_ids,
            embeddings=vectors,
            metadatas=metas if any(m is not None for m in metas) else None,
        )

    def delete(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        self._collection.delete(ids=chunk_ids)

    def query(
        self, vector: list[float], top_k: int, where: dict | None = None
    ) -> list[tuple[str, float]]:
        """-> [(chunk_id, similarity)] best-first, similarity = 1 - cosine distance."""
        count = self._collection.count()
        if count == 0 or top_k <= 0:
            return []
        res = self._collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, count),
            where=_normalize_where(where),
            include=["distances"],
        )
        ids = res["ids"][0]
        distances = (res.get("distances") or [[]])[0]
        return [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]

    def count(self) -> int:
        """Number of stored vectors (handy for the UI and tests)."""
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection, discarding every stored vector.

        Used for incompatible full rebuilds (a Chroma collection's dimension is
        pinned at first insert) and for the delete-collection operation (FR-10).
        """
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
