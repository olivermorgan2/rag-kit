"""Chunking strategies (PRD FR-4) and the factory that selects one by name.

The active strategy and its parameters are recorded per collection via
fingerprint_for; changing either flags the collection for a full reindex.
"""

from __future__ import annotations

from rag_kit.chunkers.base import Chunker, params_fingerprint
from rag_kit.chunkers.semantic import SemanticChunker
from rag_kit.chunkers.sentence import SentenceChunker
from rag_kit.chunkers.structure import StructureChunker
from rag_kit.chunkers.token import TokenChunker
from rag_kit.embeddings.base import EmbeddingProvider

STRATEGIES = ("sentence", "token", "semantic", "structure")

__all__ = [
    "STRATEGIES",
    "Chunker",
    "SemanticChunker",
    "SentenceChunker",
    "StructureChunker",
    "TokenChunker",
    "fingerprint_for",
    "get_chunker",
    "params_fingerprint",
]


def get_chunker(
    strategy: str,
    target_tokens: int,
    overlap_tokens: int = 0,
    embedder: EmbeddingProvider | None = None,
) -> Chunker:
    """Build the chunker for a strategy name.

    Raises ValueError for an unknown strategy, or for "semantic" without an embedder.
    """
    if strategy == "sentence":
        return SentenceChunker(target_tokens=target_tokens)
    if strategy == "token":
        return TokenChunker(target_tokens=target_tokens, overlap_tokens=overlap_tokens)
    if strategy == "semantic":
        if embedder is None:
            raise ValueError("the 'semantic' strategy requires an embedding provider")
        return SemanticChunker(embedder=embedder, target_tokens=target_tokens)
    if strategy == "structure":
        return StructureChunker(target_tokens=target_tokens)
    raise ValueError(f"unknown chunking strategy: {strategy!r} (expected one of {STRATEGIES})")


def fingerprint_for(strategy: str, target_tokens: int, overlap_tokens: int = 0) -> str:
    """Stable per-collection fingerprint of the strategy + parameters."""
    return params_fingerprint(
        strategy, target_tokens=target_tokens, overlap_tokens=overlap_tokens
    )
