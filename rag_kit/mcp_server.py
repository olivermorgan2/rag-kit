"""MCP server exposing rag-kit as tools (library mode).

Wraps the existing pipeline (scanner -> indexer -> hybrid_search) behind MCP
tools over named collections (see rag_kit/collections.py). No web server is
involved; each tool builds services for the target collection's data_dir.

Run with the ``rag-kit-mcp`` console script (stdio transport). Collections
home is ``$RAGKIT_HOME`` or ``~/.rag-kit``.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from rag_kit.chat import answer_turn
from rag_kit.chunkers import get_chunker
from rag_kit.collections import CollectionError, CollectionStore
from rag_kit.embeddings import EmbeddingError, get_provider
from rag_kit.indexer import IncompatibleCollectionError, Indexer, JobAlreadyRunningError
from rag_kit.llm.base import ChatError
from rag_kit.llm.openai_compatible import OpenAICompatibleChat
from rag_kit.search import hybrid_search
from rag_kit.store.chroma import ChromaVectorStore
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
_SNIPPET_CHARS = 400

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


def _parse_date_param(value: str, name: str) -> float | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").timestamp()
    except ValueError as exc:
        raise CollectionError(f"Invalid {name} date value: {value!r}") from exc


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


def create_collection(
    name: str,
    folders: list[str],
    scope: str = "local",
    model: str = "openai/text-embedding-3-small",
    chunking: str = "sentence",
    target_tokens: int = 800,
    include: str = "",
    exclude: str = "",
) -> dict:
    """Register a named collection and return its index plan + cost estimate.

    Embeds NOTHING — call index_collection to build the index. scope='local'
    stores the index inside the folder (.rag-kit/<name>); 'global' stores it
    under the rag-kit home. include/exclude are comma-separated glob patterns
    applied to every folder.
    """
    provider, model_id, price = _provider_for_model(model)
    folder_specs = [
        {"path": str(Path(f).expanduser().resolve()), "include": include, "exclude": exclude}
        for f in folders
    ]
    store = _store()
    record = store.create(
        name=name, folders=folder_specs, scope=scope, embedding_provider=provider,
        embedding_model=model_id, embedding_price_per_mtok=price,
        chunking_strategy=chunking, chunk_target_tokens=target_tokens,
    )
    settings = store.settings_for(name)
    registry = SqliteRegistry(settings.data_dir / "registry.db")
    try:
        for f in folder_specs:
            registry.add_watched_folder(f["path"], f["include"], f["exclude"])
        # plan() reads only settings + registry + the scanner, so the heavy
        # services (vectors, embedder, chunker) are not built here.
        plan = Indexer(settings, registry, None, None, None).plan()
    except Exception as exc:
        store.delete(name)
        raise CollectionError(
            f"Failed to plan collection {name!r} ({exc}); the registration was rolled back."
        ) from exc
    finally:
        registry.close()
    return {
        "collection": record,
        "plan": {
            "new": len(plan.new),
            "modified": len(plan.modified),
            "deleted": len(plan.deleted),
            "unchanged": len(plan.unchanged),
            "estimated_tokens": plan.estimated_tokens,
            "estimated_cost_usd": round(plan.estimated_cost_usd, 6),
        },
        "next_step": (
            "Nothing has been embedded yet. Confirm the cost with the user, then call "
            "index_collection to build the index."
        ),
    }


def _services(settings):
    """Build the full pipeline for one collection (mirrors web.app wiring).

    Closes the registry if any later construction step fails; user-correctable
    problems (e.g. a missing API key) surface as CollectionError.
    """
    registry = SqliteRegistry(settings.data_dir / "registry.db")
    try:
        vectors = ChromaVectorStore(settings.data_dir / "chroma")
        embedder = get_provider(settings)
        chunker = get_chunker(
            settings.chunking_strategy, settings.chunk_target_tokens,
            settings.chunk_overlap_tokens, embedder=embedder,
        )
        indexer = Indexer(settings, registry, vectors, embedder, chunker)
    except ValueError as exc:
        registry.close()
        hint = (
            " For a keyless, fully local option, use the 'local' embedding model."
            if "API key" in str(exc) else ""
        )
        raise CollectionError(f"{exc}{hint}") from exc
    except Exception:
        registry.close()
        raise
    return registry, vectors, embedder, indexer


def index_collection(name: str, full_rebuild: bool = False) -> dict:
    """Run the index for a collection (parse -> chunk -> embed -> store).

    Incremental by default: unchanged files are skipped, deleted files removed.
    full_rebuild re-embeds everything (required after a config change).
    """
    settings = _store().settings_for(name)
    registry, _vectors, _embedder, indexer = _services(settings)
    try:
        counts = indexer.run(full_rebuild=full_rebuild)
    except IncompatibleCollectionError as exc:
        raise CollectionError(
            f"{exc} Re-run with full_rebuild=true to rebuild this collection, or create a "
            "sibling collection to keep the existing index."
        ) from exc
    except (EmbeddingError, JobAlreadyRunningError) as exc:
        raise CollectionError(str(exc)) from exc
    finally:
        registry.close()
    return {"counts": counts}


def search(
    collection: str,
    query: str,
    top_k: int | None = None,
    modified_after: str = "",
    modified_before: str = "",
) -> dict:
    """Hybrid (vector + keyword) search over a collection.

    Results carry full provenance: path, title, heading, offsets, and whether
    each hit matched semantically, by keyword, or both.
    """
    if top_k is not None and top_k < 1:
        raise CollectionError(f"top_k must be >= 1 (got {top_k}).")
    modified_after_ts = _parse_date_param(modified_after, "modified_after")
    modified_before_ts = _parse_date_param(modified_before, "modified_before")
    store = _store()
    settings = store.settings_for(collection)
    if top_k is not None:
        settings = settings.model_copy(update={"top_k": top_k})
    registry, vectors, embedder, _indexer = _services(settings)
    try:
        hits = hybrid_search(
            query,
            settings,
            registry,
            vectors,
            embedder,
            modified_after=modified_after_ts,
            modified_before=modified_before_ts,
        )
        rows = {r["chunk_id"]: r for r in registry.get_chunks([h.chunk_id for h in hits])}
    except EmbeddingError as exc:
        raise CollectionError(str(exc)) from exc
    finally:
        registry.close()
    results = []
    for rank, h in enumerate(hits, start=1):
        row = rows.get(h.chunk_id, {})
        results.append({
            "rank": rank,
            "score": round(h.score, 4),
            "matched_by": sorted(h.matched_by),
            "path": h.path,
            "title": h.title,
            "heading": h.heading,
            "snippet": h.text[:_SNIPPET_CHARS],
            "text": h.text,
            "chunk_index": row.get("chunk_index"),
            "page": row.get("page"),
            "start_offset": row.get("start_offset"),
            "end_offset": row.get("end_offset"),
            "token_count": row.get("token_count"),
        })
    return {"results": results, "collection": collection, "query": query}


def ask(collection: str, question: str) -> dict:
    """Single-shot grounded QA over a collection.

    Retrieves chunks for ``question`` via the existing hybrid search pipeline
    (same as ``search``), then synthesizes a natural-language answer via the
    configured chat model (``chat_base_url`` / ``chat_model`` settings). No
    conversation state is held — each call is independent.
    """
    store = _store()
    settings = store.settings_for(collection)
    registry, vectors, embedder, _indexer = _services(settings)
    try:
        api_key = settings.resolve_api_key()
        if not api_key:
            raise CollectionError(
                "The chat provider needs an API key, but none is configured. Set the "
                "RAGKIT_API_KEY or OPENROUTER_API_KEY environment variable "
                "(see .env.example)."
            )
        provider = OpenAICompatibleChat(
            base_url=settings.chat_base_url,
            model=settings.chat_model,
            api_key=api_key,
        )
        result = answer_turn(
            provider, settings, registry, vectors, embedder,
            history=[], message=question,
        )
    except (EmbeddingError, ChatError) as exc:
        raise CollectionError(str(exc)) from exc
    finally:
        registry.close()
    return {
        "answer": result["response"].content,
        "citations": result["citations"],
        "rewritten_query": result["rewritten_query"],
        "collection": collection,
        "question": question,
    }


def delete_collection(name: str) -> dict:
    """Delete a collection's index and registry entry. Source files are untouched."""
    record = _store().delete(name)
    return {
        "deleted": name,
        "removed_index_dir": record["data_dir"],
        "note": "Watched source files were not touched.",
    }


def main() -> None:
    for fn in _TOOLS:
        mcp.tool()(fn)
    mcp.run()


_TOOLS = [
    list_models,
    list_collections,
    create_collection,
    index_collection,
    search,
    ask,
    delete_collection,
]
