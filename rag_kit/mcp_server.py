"""MCP server exposing rag-kit as tools (library mode).

Wraps the existing pipeline (scanner -> indexer -> hybrid_search) behind MCP
tools over named collections (see rag_kit/collections.py). No web server is
involved; each tool builds services for the target collection's data_dir.

Run with the ``rag-kit-mcp`` console script (stdio transport). Collections
home is ``$RAGKIT_HOME`` or ``~/.rag-kit``.
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from rag_kit.collections import CollectionStore
from rag_kit.store.sqlite import SqliteRegistry

#: Curated OpenRouter models (plus the offline option). Prices are USD/MTok;
#: this is data — update freely as the market moves.
CURATED_MODELS = [
    {
        "id": "openai/text-embedding-3-small",
        "provider": "openai_compatible",
        "price_per_mtok": 0.02,
        "dimension": 1536,
        "note": "Default. Strong quality for the cost; fine for most corpora.",
    },
    {
        "id": "openai/text-embedding-3-large",
        "provider": "openai_compatible",
        "price_per_mtok": 0.13,
        "dimension": 3072,
        "note": "Higher retrieval quality, ~6x the cost of -small.",
    },
    {
        "id": "qwen/qwen3-embedding-8b",
        "provider": "openai_compatible",
        "price_per_mtok": 0.01,
        "dimension": 4096,
        "note": "Strong multilingual performance, very cheap.",
    },
    {
        "id": "local",
        "provider": "local",
        "price_per_mtok": 0.0,
        "dimension": 384,
        "note": "all-MiniLM-L6-v2 on-device: $0, fully offline; needs "
        "`uv sync --extra local`. Lower quality than API models.",
    },
]

_DEFAULT_PRICE_PER_MTOK = 0.02

mcp = FastMCP("rag-kit")


def _store() -> CollectionStore:
    return CollectionStore(Path(os.environ.get("RAGKIT_HOME", "~/.rag-kit")))


def _provider_for_model(model: str) -> tuple[str, str, float]:
    """Map a model choice to (embedding_provider, model_id, price_per_mtok)."""
    if model == "local":
        return "local", "all-MiniLM-L6-v2", 0.0
    if model == "fake":  # deterministic test provider
        return "fake", "fake", 0.0
    for entry in CURATED_MODELS:
        if entry["id"] == model:
            return "openai_compatible", model, entry["price_per_mtok"]
    return "openai_compatible", model, _DEFAULT_PRICE_PER_MTOK


def list_models() -> dict:
    """Curated embedding models with prices, plus how to use any other model."""
    return {
        "models": CURATED_MODELS,
        "note": (
            "Any OpenRouter embedding model ID is accepted, not just these; unknown IDs "
            "use a default price of $0.02/MTok for estimates, so the cost preview may be "
            "off. 'local' runs on-device with no API key."
        ),
    }


def list_collections() -> dict:
    """All known collections with config, document counts, and last-indexed time."""
    records, pruned = _store().list()
    collections = []
    for r in records:
        registry = SqliteRegistry(Path(r["data_dir"]) / "registry.db")
        try:
            doc_count = len(registry.list_documents())
            runs = registry.list_runs(limit=1)
        finally:
            registry.close()
        collections.append(
            {**r, "doc_count": doc_count,
             "last_indexed": runs[0]["finished_at"] if runs else None}
        )
    return {"collections": collections, "pruned": pruned}


def main() -> None:
    for fn in _TOOLS:
        mcp.tool()(fn)
    mcp.run()


_TOOLS = [list_models, list_collections]
