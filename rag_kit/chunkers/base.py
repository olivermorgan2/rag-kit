"""Chunker protocol.

Strategies follow arXiv:2601.14123 — sentence (default), token, semantic,
structure. A chunker takes a ParsedDocument and returns ordered Chunks. The
active strategy + params are recorded per collection; changing them requires
a full reindex.
"""

from __future__ import annotations

from typing import Protocol

from rag_kit.types import Chunk, ParsedDocument


class Chunker(Protocol):
    name: str

    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


def params_fingerprint(name: str, **params) -> str:
    """Stable string identifying a strategy + parameters, stored per collection."""
    items = ",".join(f"{k}={params[k]}" for k in sorted(params))
    return f"{name}({items})"
