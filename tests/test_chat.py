"""Tests for rag_kit.chat: condense_query, build_answer, answer_turn."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_kit.chat import (
    answer_turn,
    answer_turn_stream,
    build_answer,
    condense_query,
    stream_answer,
    GROUNDING_SYSTEM_PROMPT,
)
from rag_kit.config import Settings
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.llm import ChatResponse, FakeChat
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry
from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ScannedFile, SearchResult

# ---------------------------------------------------------------------------------
# RecordingChat: a ChatProvider that captures every call's messages.
# ---------------------------------------------------------------------------------


class RecordingChat:
    """A ChatProvider that records every call's messages and returns a canned response."""

    def __init__(self, response: str = "ok") -> None:
        self._response = response
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], *, stream: bool = False) -> ChatResponse:
        self.calls.append(messages)
        return ChatResponse(
            content=self._response,
            prompt_tokens=0,
            completion_tokens=0,
            model="recorder",
        )


# ---------------------------------------------------------------------------------
# condense_query
# ---------------------------------------------------------------------------------


class TestCondenseQuery:
    def test_skips_llm_on_empty_history_returns_message_verbatim(self):
        provider = RecordingChat()
        result = condense_query(provider, [], "what is the battery life?")
        assert result == "what is the battery life?"
        assert provider.calls == []  # no LLM call was made

    def test_calls_provider_and_returns_stripped_content_when_history_nonempty(self):
        provider = RecordingChat(response="  what is the iphone battery life?  \n")
        history = [
            {"role": "user", "content": "tell me about the new iphone"},
            {"role": "assistant", "content": "the new iphone is..."},
        ]
        result = condense_query(provider, history, "what about its battery life?")
        assert result == "what is the iphone battery life?"
        assert len(provider.calls) == 1
        # The condense prompt is sent as the system message, then history, then the new message.
        messages = provider.calls[0]
        assert messages[0]["role"] == "system"
        assert messages[-1] == {"role": "user", "content": "what about its battery life?"}
        # History is forwarded verbatim, between the system message and the new user message.
        assert messages[1:-1] == history


# ---------------------------------------------------------------------------------
# build_answer
# ---------------------------------------------------------------------------------


def make_chunk(
    chunk_id: str = "c1",
    path: str = "/corpus/doc.md",
    heading: str | None = "Intro",
    text: str = "the system uses chroma for vector storage",
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="doc-1",
        path=path,
        title="Doc",
        heading=heading,
        text=text,
        score=1.0,
        matched_by={"vector"},
    )


class TestBuildAnswer:
    def test_grounding_instruction_appears_in_messages(self):
        provider = RecordingChat()
        chunks = [make_chunk(text="the sky is blue")]
        build_answer(provider, "query", [], chunks, "what color is the sky?")

        assert len(provider.calls) == 1
        messages = provider.calls[0]
        assert any(
            GROUNDING_SYSTEM_PROMPT in m.get("content", "")
            for m in messages
            if m.get("role") == "system"
        )

    def test_citations_enumerate_in_input_order(self):
        provider = RecordingChat()
        chunks = [
            make_chunk(chunk_id="c1", path="/a.md", heading="A", text="first chunk text"),
            make_chunk(chunk_id="c2", path="/b.md", heading="B", text="second chunk text"),
            make_chunk(chunk_id="c3", path="/c.md", heading=None, text="third chunk text"),
        ]
        build_answer(provider, "query", [], chunks, "question?")

        messages = provider.calls[0]
        # The chunks enumeration lives in a user message after the system message.
        sources_msg = next(
            m for m in messages[1:] if m["role"] == "user" and "[1]" in m["content"]
        )
        content = sources_msg["content"]
        # The three chunks appear in order, in the spec's `[N] <path> (<heading>): <text>` form.
        assert "[1] /a.md (A): first chunk text" in content
        assert "[2] /b.md (B): second chunk text" in content
        # Missing heading renders as an empty pair of parens, matching the spec.
        assert "[3] /c.md (): third chunk text" in content
        assert content.index("[1]") < content.index("[2]") < content.index("[3]")

    def test_empty_chunks_still_calls_provider_with_no_sources_note(self):
        provider = RecordingChat()
        response = build_answer(provider, "query", [], [], "what is x?")
        assert provider.calls, "build_answer must call the provider even with no chunks"
        assert isinstance(response, ChatResponse)
        sources_msg = provider.calls[0][1]
        assert sources_msg["role"] == "user"
        assert "No sources available" in sources_msg["content"]

    def test_history_and_message_appended_after_sources(self):
        provider = RecordingChat()
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        build_answer(provider, "q", history, [make_chunk()], "follow up?")

        messages = provider.calls[0]
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"  # sources enumeration
        # History follows the sources enumeration, then the new user message at the end.
        assert messages[2:4] == history
        assert messages[-1] == {"role": "user", "content": "follow up?"}

    def test_returns_chat_response_unchanged(self):
        provider = RecordingChat(response="my answer")
        response = build_answer(provider, "q", [], [make_chunk()], "question?")
        assert response.content == "my answer"
        assert response.model == "recorder"


# ---------------------------------------------------------------------------------
# answer_turn: end-to-end with FakeChat + FakeEmbeddings + SqliteRegistry + ChromaVectorStore
# ---------------------------------------------------------------------------------


@pytest.fixture()
def embedder() -> FakeEmbeddings:
    return FakeEmbeddings(dimension=64)


@pytest.fixture()
def registry(tmp_path: Path) -> SqliteRegistry:
    reg = SqliteRegistry(tmp_path / "registry.db")
    yield reg
    reg.close()


@pytest.fixture()
def vectors(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(tmp_path / "chroma")


def make_settings(**overrides) -> Settings:
    defaults = {"top_k": 5, "max_context_tokens": 2500}
    defaults.update(overrides)
    return Settings(**defaults)


def add_doc(
    registry: SqliteRegistry,
    vectors: ChromaVectorStore,
    embedder: FakeEmbeddings,
    path: str,
    texts: list[str],
    *,
    source_root: str = "/corpus",
    file_type: str = "md",
    title: str | None = None,
) -> tuple[str, list[str]]:
    """Write one document + its chunks to the registry and the vector store."""
    f = ScannedFile(
        path=Path(path),
        source_root=Path(source_root),
        file_type=file_type,
        size=sum(len(t) for t in texts),
        modified_at=1000.0,
        file_hash="hash-" + path,
    )
    chunks = [
        Chunk(text=t, chunk_index=i, token_count=estimate_tokens(t)) for i, t in enumerate(texts)
    ]
    doc_id = registry.upsert_document(f, "ok", None, chunks, title=title)
    chunk_ids = registry.get_chunk_ids(doc_id)
    metas = [
        {"doc_id": doc_id, "source_root": source_root, "file_type": file_type} for _ in texts
    ]
    vectors.add(chunk_ids, embedder.embed_texts(texts), metas)
    return doc_id, chunk_ids


class TestAnswerTurn:
    def test_empty_corpus_returns_response_with_empty_citations(
        self, registry, vectors, embedder
    ):
        # First turn (empty history) — condense_query short-circuits, so FakeChat only
        # needs the one response that build_answer will consume.
        chat = FakeChat(["I don't have enough information to answer."])

        result = answer_turn(
            chat, make_settings(), registry, vectors, embedder, history=[], message="what is x?"
        )

        assert isinstance(result, dict)
        assert result["rewritten_query"] == "what is x?"  # passed through unchanged
        assert isinstance(result["response"], ChatResponse)
        assert result["response"].content == "I don't have enough information to answer."
        assert result["citations"] == []

    def test_matching_corpus_populates_citations_in_retrieval_order(
        self, registry, vectors, embedder
    ):
        add_doc(
            registry,
            vectors,
            embedder,
            "/corpus/pets.md",
            ["pets need regular grooming and care to stay healthy"],
        )
        # A distractor that should not rank above the pets chunk.
        add_doc(registry, vectors, embedder, "/corpus/tax.md", ["quarterly tax filing deadlines"])

        chat = FakeChat(["based on the sources, regular grooming keeps pets healthy."])

        result = answer_turn(
            chat,
            make_settings(),
            registry,
            vectors,
            embedder,
            history=[],
            message="how do I care for pets?",
        )

        assert result["rewritten_query"] == "how do I care for pets?"
        assert result["response"].content.startswith("based on the sources")
        citations = result["citations"]
        assert len(citations) >= 1
        assert all(c["rank"] == i + 1 for i, c in enumerate(citations))
        assert citations[0]["path"] == "/corpus/pets.md"
        # Citation fields mirror the chunk shape exactly.
        assert {"rank", "chunk_id", "path", "heading"} == set(citations[0].keys())

    def test_nonempty_history_uses_llm_for_condense(self, registry, vectors, embedder):
        """With history, condense_query calls the LLM; FakeChat must pop the
        condense response first, then the build_answer response."""
        add_doc(
            registry,
            vectors,
            embedder,
            "/corpus/iphone.md",
            ["the new iphone has a 24 hour battery life"],
        )
        # Two scripted responses: one for condense, one for build_answer.
        chat = FakeChat(
            [
                "what is the iphone battery life?",  # condense output
                "the new iphone has a 24 hour battery life.",  # build_answer output
            ]
        )

        history = [
            {"role": "user", "content": "tell me about the new iphone"},
            {"role": "assistant", "content": "it was released last month"},
        ]
        result = answer_turn(
            chat,
            make_settings(),
            registry,
            vectors,
            embedder,
            history=history,
            message="what about its battery?",
        )

        # The rewritten query is the condense LLM's output (stripped).
        assert result["rewritten_query"] == "what is the iphone battery life?"
        # And the response came from the second FakeChat pop.
        assert result["response"].content == "the new iphone has a 24 hour battery life."
        assert isinstance(result["citations"], list)


# ---------------------------------------------------------------------------------
# stream_answer / answer_turn_stream
# ---------------------------------------------------------------------------------


class TestStreamAnswer:
    def test_stream_answer_event_order_deltas_then_final_with_citations(self):
        chat = FakeChat(["the answer is forty-two."])
        chunks = [
            make_chunk(chunk_id="c1", path="/a.md", heading="A", text="alpha"),
            make_chunk(chunk_id="c2", path="/b.md", heading=None, text="beta"),
        ]
        events = list(
            stream_answer(chat, "query", [], chunks, "what is the answer?")
        )
        deltas = [e for e in events if "delta" in e]
        finals = [e for e in events if e.get("final")]
        # Deltas: one per word, each suffixed with a space.
        assert "".join(d["delta"] for d in deltas).strip() == "the answer is forty-two."
        assert len(finals) == 1
        final = finals[0]
        assert final["content"] == "the answer is forty-two."
        assert final["model"] == "fake-chat"
        # Citations enumerate the retrieved chunks in order with their fields.
        assert final["citations"] == [
            {"rank": 1, "chunk_id": "c1", "path": "/a.md", "heading": "A"},
            {"rank": 2, "chunk_id": "c2", "path": "/b.md", "heading": None},
        ]

    def test_stream_answer_empty_chunks_yields_empty_citations(self):
        chat = FakeChat(["I don't have enough information to answer."])
        events = list(stream_answer(chat, "query", [], [], "what is x?"))
        final = next(e for e in events if e.get("final"))
        assert final["citations"] == []

    def test_stream_answer_forwards_deltas_unchanged(self):
        chat = FakeChat(["alpha beta"])
        events = list(stream_answer(chat, "q", [], [make_chunk()], "msg"))
        # Each delta event has exactly one key, "delta".
        deltas = [e for e in events if "delta" in e]
        assert all(set(e.keys()) == {"delta"} for e in deltas)
        assert [d["delta"] for d in deltas] == ["alpha ", "beta "]


class TestAnswerTurnStream:
    def test_first_event_is_rewritten_query_then_deltas_then_final(
        self, registry, vectors, embedder
    ):
        add_doc(
            registry,
            vectors,
            embedder,
            "/corpus/pets.md",
            ["pets need regular grooming and care to stay healthy"],
        )
        # First turn (empty history) — condense_query short-circuits and
        # returns the message verbatim, so FakeChat only needs the one
        # build_answer response.
        chat = FakeChat(["regular grooming keeps pets healthy."])
        events = list(
            answer_turn_stream(
                chat,
                make_settings(),
                registry,
                vectors,
                embedder,
                history=[],
                message="how do I care for pets?",
            )
        )
        # Event 1 is the rewritten-query event (no "delta" or "final" key).
        assert "rewritten_query" in events[0]
        assert events[0]["rewritten_query"] == "how do I care for pets?"
        assert len(events[0]) == 1  # only the rewritten_query key
        # Deltas come next.
        deltas = [e for e in events[1:] if "delta" in e]
        assert "".join(d["delta"] for d in deltas).strip() == "regular grooming keeps pets healthy."
        # Exactly one final event, last in the stream.
        finals = [e for e in events[1:] if e.get("final")]
        assert len(finals) == 1
        assert events[-1].get("final") is True
        final = finals[0]
        assert final["content"] == "regular grooming keeps pets healthy."
        # Citations match the retrieved chunk(s).
        assert len(final["citations"]) >= 1
        assert final["citations"][0]["path"] == "/corpus/pets.md"
        assert all(c["rank"] == i + 1 for i, c in enumerate(final["citations"]))
        assert {"rank", "chunk_id", "path", "heading"} == set(final["citations"][0].keys())

    def test_nonempty_history_uses_llm_for_condense_streaming(
        self, registry, vectors, embedder
    ):
        """With history, condense_query calls the LLM; FakeChat must pop the
        condense response first, then the streamed build_answer response."""
        add_doc(
            registry,
            vectors,
            embedder,
            "/corpus/iphone.md",
            ["the new iphone has a 24 hour battery life"],
        )
        chat = FakeChat(
            [
                "what is the iphone battery life?",  # condense output
                "the new iphone has a 24 hour battery life.",  # streamed answer
            ]
        )
        history = [
            {"role": "user", "content": "tell me about the new iphone"},
            {"role": "assistant", "content": "it was released last month"},
        ]
        events = list(
            answer_turn_stream(
                chat,
                make_settings(),
                registry,
                vectors,
                embedder,
                history=history,
                message="what about its battery?",
            )
        )
        assert events[0]["rewritten_query"] == "what is the iphone battery life?"
        # The streamed answer joins back to the second scripted response.
        deltas = [e for e in events[1:] if "delta" in e]
        assert (
            "".join(d["delta"] for d in deltas).strip()
            == "the new iphone has a 24 hour battery life."
        )
        assert events[-1].get("final") is True

    def test_answer_turn_stream_is_a_generator(self, registry, vectors, embedder):
        import types

        chat = FakeChat(["x"])
        gen = answer_turn_stream(
            chat,
            make_settings(),
            registry,
            vectors,
            embedder,
            history=[],
            message="q",
        )
        # Must be a generator — the caller starts receiving events lazily, so
        # nothing runs until the first next() (and the FakeChat queue is left
        # untouched).
        assert isinstance(gen, types.GeneratorType)
        assert chat._responses == ["x"]  # not yet popped
