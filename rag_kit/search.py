"""Hybrid search: vector + FTS5 keyword retrieval fused with reciprocal rank fusion.

Implements PRD FR-8/FR-9. The query is embedded and matched against the vector
store, and run as a keyword query against the SQLite FTS5 mirror. Both rankings
are fused with reciprocal rank fusion (k=60); results are enriched from the
registry and truncated to the configured top_k and context-token budget.
"""

from __future__ import annotations

from rag_kit.config import Settings
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.store.base import Registry, VectorStore
from rag_kit.types import SearchResult

# Standard RRF damping constant; rank contributions are 1 / (RRF_K + rank).
RRF_K = 60


def _rrf_fuse(
    legs: dict[str, list[tuple[str, float]]],
) -> tuple[dict[str, float], dict[str, set[str]]]:
    """Fuse per-leg rankings -> (chunk_id -> rrf score, chunk_id -> matched legs)."""
    scores: dict[str, float] = {}
    matched: dict[str, set[str]] = {}
    for leg_name, hits in legs.items():
        for rank, (chunk_id, _leg_score) in enumerate(hits, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            matched.setdefault(chunk_id, set()).add(leg_name)
    return scores, matched


def hybrid_search(
    query: str,
    settings: Settings,
    registry: Registry,
    vectors: VectorStore,
    embedder: EmbeddingProvider,
    source_root: str | None = None,
    file_type: str | None = None,
    modified_after: float | None = None,
    modified_before: float | None = None,
) -> list[SearchResult]:
    """Run hybrid (vector + keyword) search and return fused, enriched results.

    Each leg retrieves top_k * 3 candidates so fusion has enough overlap to
    work with; the fused list is cut to settings.top_k results and to a
    cumulative settings.max_context_tokens token budget.
    """
    fetch_k = settings.top_k * 3

    # Vector leg: filters are pushed down to the vector store via metadata.
    where: dict = {}
    if source_root is not None:
        where["source_root"] = source_root
    if file_type is not None:
        where["file_type"] = file_type
    modified_where: dict[str, float] = {}
    if modified_after is not None:
        modified_where["$gte"] = modified_after
    if modified_before is not None:
        modified_where["$lt"] = modified_before
    if modified_where:
        where["modified_at"] = modified_where
    query_vector = embedder.embed_query(query)
    vector_hits = vectors.query(query_vector, fetch_k, where=where or None)

    # Keyword leg: FTS5 has no metadata, so filters are applied by joining
    # chunk metadata from the registry and dropping non-matching hits.
    keyword_hits = registry.keyword_search(query, fetch_k)
    if where and keyword_hits:
        rows = registry.get_chunks([chunk_id for chunk_id, _ in keyword_hits])
        allowed = {
            row["chunk_id"]
            for row in rows
            if (source_root is None or row["source_root"] == source_root)
            and (file_type is None or row["file_type"] == file_type)
            and _matches_modified_range(row["modified_at"], modified_after, modified_before)
        }
        keyword_hits = [(cid, score) for cid, score in keyword_hits if cid in allowed]

    rrf_scores, matched_by = _rrf_fuse({"vector": vector_hits, "keyword": keyword_hits})
    if not rrf_scores:
        return []

    # Best-first; ties broken by chunk_id for determinism.
    ordered = sorted(rrf_scores, key=lambda cid: (-rrf_scores[cid], cid))

    # Enrich with document metadata; unknown chunk_ids (e.g. a vector hit whose
    # registry row is gone) are silently skipped.
    row_by_id = {row["chunk_id"]: row for row in registry.get_chunks(ordered)}

    results: list[SearchResult] = []
    used_tokens = 0
    for chunk_id in ordered:
        if len(results) >= settings.top_k:
            break
        row = row_by_id.get(chunk_id)
        if row is None:
            continue
        token_count = int(row["token_count"] or 0)
        if used_tokens + token_count > settings.max_context_tokens:
            break
        used_tokens += token_count
        results.append(
            SearchResult(
                chunk_id=chunk_id,
                doc_id=row["doc_id"],
                path=row["path"],
                title=row["title"],
                heading=row["heading"],
                text=row["text"],
                score=rrf_scores[chunk_id],
                matched_by=matched_by[chunk_id],
            )
        )

    # Normalize RRF scores to 0..1 across the returned results (top hit = 1.0).
    if results:
        max_score = max(r.score for r in results)
        for r in results:
            r.score = r.score / max_score if max_score > 0 else 1.0
    return results


def _matches_modified_range(
    modified_at: float | None,
    modified_after: float | None,
    modified_before: float | None,
) -> bool:
    if modified_at is None:
        return modified_after is None and modified_before is None
    return (
        (modified_after is None or modified_at >= modified_after)
        and (modified_before is None or modified_at < modified_before)
    )
