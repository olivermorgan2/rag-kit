"""MCP tool functions, exercised directly (no MCP client needed)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from rag_kit import mcp_server
from rag_kit.collections import CollectionError
from rag_kit.embeddings import EmbeddingError
from rag_kit.indexer import JobAlreadyRunningError
from rag_kit.llm import FakeChat


@pytest.fixture()
def home(tmp_path, monkeypatch):
    home = tmp_path / "rk-home"
    monkeypatch.setenv("RAGKIT_HOME", str(home))
    return home


@pytest.fixture()
def corpus(tmp_path):
    folder = tmp_path / "book"
    folder.mkdir()
    (folder / "ch1.md").write_text(
        "# Jidoka\n\nStop the line when you detect a defect. Quality is built in.\n"
    )
    (folder / "ch2.md").write_text(
        "# Kaizen\n\nContinuous improvement compounds. Small steps, every day.\n"
    )
    return folder


def test_list_models_has_curated_entries_and_local():
    out = mcp_server.list_models()
    ids = [m["id"] for m in out["models"]]
    assert "openai/text-embedding-3-small" in ids
    assert "local" in ids
    assert out["note"]  # explains any-OpenRouter-ID + local option


def test_list_collections_empty(home):
    out = mcp_server.list_collections()
    assert out == {"collections": [], "pruned": []}


def test_provider_for_model_mapping():
    assert mcp_server._provider_for_model("local") == ("local", "all-MiniLM-L6-v2", 0.0)
    assert mcp_server._provider_for_model("fake") == ("fake", "fake", 0.0)
    provider, model, price = mcp_server._provider_for_model("openai/text-embedding-3-large")
    assert (provider, model) == ("openai_compatible", "openai/text-embedding-3-large")
    assert price == 0.13
    # Unknown IDs pass through with the default price.
    provider, model, price = mcp_server._provider_for_model("someorg/new-embedder")
    assert (provider, model, price) == ("openai_compatible", "someorg/new-embedder", 0.02)


def test_create_collection_registers_and_plans_without_embedding(home, corpus):
    out = mcp_server.create_collection(
        name="book", folders=[str(corpus)], scope="local", model="fake",
        chunking="structure",
    )
    assert out["collection"]["name"] == "book"
    assert out["collection"]["data_dir"] == str(corpus / ".rag-kit" / "book")
    assert out["plan"]["new"] == 2
    assert out["plan"]["estimated_tokens"] > 0
    assert out["plan"]["estimated_cost_usd"] == 0.0  # fake provider is free
    assert "index_collection" in out["next_step"]
    # Nothing embedded yet: no run recorded.
    listed = mcp_server.list_collections()
    assert listed["collections"][0]["doc_count"] == 0
    assert listed["collections"][0]["last_indexed"] is None


def test_create_collection_rejects_missing_folder(home, tmp_path):
    with pytest.raises(CollectionError, match="Not a directory"):
        mcp_server.create_collection(
            name="book", folders=[str(tmp_path / "nope")], scope="global", model="fake",
        )


def test_create_collection_rolls_back_on_plan_failure(home, corpus, monkeypatch):
    def boom(self, full_rebuild=False):
        raise OSError("disk exploded")

    # Use a separate monkeypatch context for the plan mock to avoid undoing RAGKIT_HOME
    with patch.object(mcp_server.Indexer, "plan", boom):
        with pytest.raises(CollectionError, match="rolled back"):
            mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                         model="fake")
    assert mcp_server.list_collections()["collections"] == []
    out = mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                       model="fake")
    assert out["collection"]["name"] == "book"


def test_index_collection_builds_index(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake", chunking="structure")
    out = mcp_server.index_collection("book")
    assert out["counts"]["new"] == 2
    assert out["counts"]["failed"] == 0
    assert out["counts"]["chunks"] > 0
    listed = mcp_server.list_collections()
    assert listed["collections"][0]["doc_count"] == 2
    assert listed["collections"][0]["last_indexed"] is not None


def test_index_collection_incremental_noop(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    out = mcp_server.index_collection("book")
    assert out["counts"]["new"] == 0
    assert out["counts"]["skipped"] == 2


def test_index_collection_fingerprint_mismatch_is_actionable(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake", chunking="sentence")
    mcp_server.index_collection("book")
    # Simulate a hand-edited registry record changing the chunking strategy.
    store = mcp_server._store()
    records = store._read()
    records["book"]["chunking_strategy"] = "token"
    store._write(records)
    with pytest.raises(CollectionError, match="full_rebuild"):
        mcp_server.index_collection("book")
    out = mcp_server.index_collection("book", full_rebuild=True)  # recovery path
    assert out["counts"]["failed"] == 0


def test_index_unknown_collection(home):
    with pytest.raises(CollectionError, match="Unknown collection"):
        mcp_server.index_collection("nope")


def test_index_collection_missing_api_key_raises_collection_error(home, corpus, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("RAGKIT_API_KEY", raising=False)
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="openai/text-embedding-3-small")
    with pytest.raises(CollectionError, match="API key"):
        mcp_server.index_collection("book")


def test_index_collection_wraps_job_already_running(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    with patch.object(mcp_server.Indexer, "run",
                      side_effect=JobAlreadyRunningError("an indexing job is already running")):
        with pytest.raises(CollectionError, match="already running"):
            mcp_server.index_collection("book")


def test_search_returns_provenance(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake", chunking="structure")
    mcp_server.index_collection("book")
    out = mcp_server.search("book", "stop the line defect jidoka")
    assert out["results"], "expected at least one hit"
    top = out["results"][0]
    assert top["path"].endswith("ch1.md")
    assert top["heading"] == "Jidoka"
    assert set(top) >= {"rank", "score", "matched_by", "path", "title", "heading",
                        "snippet", "text", "chunk_index", "start_offset", "end_offset",
                        "token_count"}


def test_search_respects_top_k(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    out = mcp_server.search("book", "improvement", top_k=1)
    assert len(out["results"]) <= 1


def test_search_date_filter_respects_modified_range(home, corpus):
    ch1 = corpus / "ch1.md"
    ch2 = corpus / "ch2.md"
    ch1.write_text("# Old\n\ncommondate old document")
    ch2.write_text("# New\n\ncommondate new document")
    old_ts = datetime.strptime("2024-01-01", "%Y-%m-%d").timestamp()
    new_ts = datetime.strptime("2026-01-01", "%Y-%m-%d").timestamp()
    os.utime(ch1, (old_ts, old_ts))
    os.utime(ch2, (new_ts, new_ts))

    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake", chunking="structure")
    mcp_server.index_collection("book")

    after = mcp_server.search("book", "commondate", modified_after="2025-01-01")
    before = mcp_server.search("book", "commondate", modified_before="2025-01-01")

    assert [Path(r["path"]).name for r in after["results"]] == ["ch2.md"]
    assert [Path(r["path"]).name for r in before["results"]] == ["ch1.md"]


def test_search_date_rejects_malformed_value(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")

    with pytest.raises(CollectionError, match="modified_after.*not-a-date"):
        mcp_server.search("book", "anything", modified_after="not-a-date")


def test_sibling_collections_with_different_configs_coexist(home, corpus):
    for name, chunking in [("book-sentence", "sentence"), ("book-structure", "structure")]:
        mcp_server.create_collection(name=name, folders=[str(corpus)], scope="global",
                                     model="fake", chunking=chunking)
        mcp_server.index_collection(name)
    listed = mcp_server.list_collections()
    assert [c["name"] for c in listed["collections"]] == ["book-sentence", "book-structure"]
    assert all(c["doc_count"] == 2 for c in listed["collections"])
    assert mcp_server.search("book-structure", "kaizen improvement")["results"]
    assert mcp_server.search("book-sentence", "kaizen improvement")["results"]


def test_delete_collection_removes_index_not_sources(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    out = mcp_server.delete_collection("book")
    assert out["deleted"] == "book"
    assert not (corpus / ".rag-kit" / "book").exists()
    assert (corpus / "ch1.md").exists()
    assert mcp_server.list_collections()["collections"] == []


def test_search_wraps_embedding_error(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    with patch.object(mcp_server, "hybrid_search", side_effect=EmbeddingError("bad key")):
        with pytest.raises(CollectionError, match="bad key"):
            mcp_server.search("book", "anything")


def test_search_rejects_bad_top_k(home, corpus):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    with pytest.raises(CollectionError, match="top_k"):
        mcp_server.search("book", "anything", top_k=0)


def test_create_collection_exclude_pattern_shrinks_plan(home, corpus):
    out_all = mcp_server.create_collection(name="all", folders=[str(corpus)],
                                           scope="global", model="fake")
    out_filtered = mcp_server.create_collection(name="filtered", folders=[str(corpus)],
                                                scope="global", model="fake",
                                                exclude="ch2*")
    assert out_all["plan"]["new"] == 2
    assert out_filtered["plan"]["new"] == 1


# --------------------------------------------------------------------------- #
# ask — single-shot grounded QA over a collection
# --------------------------------------------------------------------------- #


def test_ask_returns_answer_and_citations(home, corpus, monkeypatch):
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake", chunking="structure")
    mcp_server.index_collection("book")
    # A non-empty API key satisfies `ask`'s chat-key check; the actual value
    # is irrelevant because OpenAICompatibleChat is patched out below.
    monkeypatch.setenv("RAGKIT_API_KEY", "fake-test-key")

    # The fake chat provider stands in for the real OpenAI-compatible client so
    # the real `ask()` path runs end-to-end except for the network call.
    fake_chat = FakeChat(["Stop the line when you detect a defect — that is jidoka."])
    with patch.object(mcp_server, "OpenAICompatibleChat", return_value=fake_chat):
        out = mcp_server.ask("book", "stop the line defect jidoka")

    assert out["answer"] == "Stop the line when you detect a defect — that is jidoka."
    assert out["collection"] == "book"
    assert out["question"] == "stop the line defect jidoka"
    # First turn (empty history) — condense_query short-circuits, so the
    # rewritten query equals the question verbatim.
    assert out["rewritten_query"] == "stop the line defect jidoka"
    # Citations are non-empty and reference the retrieved chunks (path/heading
    # fields match the search-result shape).
    assert out["citations"], "expected at least one citation"
    paths = {c["path"] for c in out["citations"]}
    assert any(p.endswith("ch1.md") for p in paths)
    assert all({"rank", "chunk_id", "path", "heading"} == set(c) for c in out["citations"])
    assert all(c["rank"] == i + 1 for i, c in enumerate(out["citations"]))


def test_ask_missing_api_key_raises_collection_error(home, corpus, monkeypatch):
    # Use the fake embedding provider so the embedding API key check in
    # `_services` does not fire first; the chat-provider key check in `ask`
    # is the one under test.
    mcp_server.create_collection(name="book", folders=[str(corpus)], scope="local",
                                 model="fake")
    mcp_server.index_collection("book")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("RAGKIT_API_KEY", raising=False)

    with pytest.raises(CollectionError, match="RAGKIT_API_KEY or OPENROUTER_API_KEY"):
        mcp_server.ask("book", "anything")


def test_ask_unknown_collection_raises(home):
    with pytest.raises(CollectionError, match="Unknown collection"):
        mcp_server.ask("nope", "anything")
