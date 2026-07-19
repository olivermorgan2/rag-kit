"""Per-turn chat orchestration: condense → retrieve → answer.

Pure logic — no I/O beyond the injected :class:`ChatProvider` and the
existing :func:`rag_kit.search.hybrid_search`. A later task wires these
into a web route; this module is the reusable core.

``build_answer`` / ``answer_turn`` are non-streaming and return a single
:class:`ChatResponse` (or dict wrapping one). ``stream_answer`` /
``answer_turn_stream`` are generator-based counterparts that forward
``{"delta": ...}`` events as they arrive, then one final event with the
full text, usage counts, and citations.
"""

from __future__ import annotations

from typing import Iterator

from rag_kit.config import Settings
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.llm.base import ChatProvider, ChatResponse
from rag_kit.search import hybrid_search
from rag_kit.store.base import Registry, VectorStore
from rag_kit.types import SearchResult

CONDENSE_SYSTEM_PROMPT = (
    "You are a search-query rewriter. Rewrite the user's latest message as one "
    "standalone search query that captures what they are asking, given the "
    "conversation so far. Output only the rewritten query — no quotation marks, "
    "no commentary."
)

GROUNDING_SYSTEM_PROMPT = (
    "Answer the user's question using only the numbered sources provided below. "
    "If none of the sources are relevant, say you don't have enough information "
    "to answer — never invent facts."
)


def condense_query(provider: ChatProvider, history: list[dict], message: str) -> str:
    """Rewrite ``message`` as a standalone search query.

    First turn (empty ``history``) is short-circuited: ``message`` is returned
    verbatim with no LLM call. Otherwise the provider is asked to rewrite the
    latest message in light of the conversation so far.
    """
    if not history:
        return message
    messages = [
        {"role": "system", "content": CONDENSE_SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": message},
    ]
    response = provider.complete(messages)
    return response.content.strip()


def _build_answer_messages(
    history: list[dict], chunks: list[SearchResult], message: str
) -> list[dict]:
    """Shared prompt assembly for ``build_answer`` and ``stream_answer``.

    The message list is: a system message with grounding instructions, a user
    message enumerating the chunks as ``[1] <path> (<heading>): <text>`` (or a
    note that no sources are available when ``chunks`` is empty), the caller-
    supplied ``history``, and finally the user's ``message``.
    """
    sources_lines = [
        f"[{i}] {chunk.path} ({chunk.heading or ''}): {chunk.text}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    sources_content = (
        "\n".join(sources_lines) if sources_lines else "No sources available."
    )
    return [
        {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
        {"role": "user", "content": sources_content},
        *history,
        {"role": "user", "content": message},
    ]


def build_answer(
    provider: ChatProvider,
    query: str,
    history: list[dict],
    chunks: list[SearchResult],
    message: str,
) -> ChatResponse:
    """Build a grounded answer prompt and call the provider.

    ``query`` is the rewritten search query; it is accepted for traceability
    and forward-compatibility (later tasks may surface it in the UI or use it
    for prompt-level tuning) but is not part of the prompt itself: the LLM
    answers the user's actual ``message``.

    The provider's :class:`ChatResponse` is returned unchanged.
    """
    messages = _build_answer_messages(history, chunks, message)
    return provider.complete(messages)


def stream_answer(
    provider: ChatProvider,
    query: str,
    history: list[dict],
    chunks: list[SearchResult],
    message: str,
) -> Iterator[dict]:
    """Streaming counterpart to :func:`build_answer`.

    Forwards every ``{"delta": ...}`` event from the provider unchanged, and
    when the provider emits its ``{"final": ...}`` event, adds a ``citations``
    key (one ``{"rank", "chunk_id", "path", "heading"}`` per retrieved chunk,
    in input order) before yielding it. ``query`` is accepted for parity with
    ``build_answer`` (traceability) and is not part of the prompt.
    """
    messages = _build_answer_messages(history, chunks, message)
    citations = [
        {
            "rank": i,
            "chunk_id": chunk.chunk_id,
            "path": chunk.path,
            "heading": chunk.heading,
        }
        for i, chunk in enumerate(chunks, start=1)
    ]
    for event in provider.complete(messages, stream=True):
        if event.get("final"):
            yield {**event, "citations": citations}
        else:
            yield event


def answer_turn(
    provider: ChatProvider,
    settings: Settings,
    registry: Registry,
    vectors: VectorStore,
    embedder: EmbeddingProvider,
    history: list[dict],
    message: str,
) -> dict:
    """Run one full grounded-QA turn: condense → retrieve → answer.

    Returns ``{"rewritten_query": str, "response": ChatResponse, "citations":
    list[dict]}`` where each citation is ``{"rank", "chunk_id", "path",
    "heading"}`` in the same order as the retrieved ``chunks``.
    """
    rewritten_query = condense_query(provider, history, message)
    chunks = hybrid_search(rewritten_query, settings, registry, vectors, embedder)
    chat_response = build_answer(provider, rewritten_query, history, chunks, message)
    citations = [
        {
            "rank": i,
            "chunk_id": chunk.chunk_id,
            "path": chunk.path,
            "heading": chunk.heading,
        }
        for i, chunk in enumerate(chunks, start=1)
    ]
    return {
        "rewritten_query": rewritten_query,
        "response": chat_response,
        "citations": citations,
    }


def answer_turn_stream(
    provider: ChatProvider,
    settings: Settings,
    registry: Registry,
    vectors: VectorStore,
    embedder: EmbeddingProvider,
    history: list[dict],
    message: str,
) -> Iterator[dict]:
    """Streaming counterpart to :func:`answer_turn`.

    Yields ``{"rewritten_query": str}`` first (so the UI can show
    "searched for: ..." before the answer starts arriving), then forwards
    every event from :func:`stream_answer` in order: delta events, then one
    final event with citations.
    """
    rewritten_query = condense_query(provider, history, message)
    yield {"rewritten_query": rewritten_query}
    chunks = hybrid_search(rewritten_query, settings, registry, vectors, embedder)
    yield from stream_answer(provider, rewritten_query, history, chunks, message)
