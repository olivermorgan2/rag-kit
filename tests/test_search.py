"""Tests for rag_kit.search.hybrid_search over real SQLite + Chroma stores."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_kit.config import Settings
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.search import hybrid_search
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry
from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ScannedFile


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
    embed: bool = True,
    modified_at: float = 1000.0,
) -> tuple[str, list[str]]:
    """Write a document + chunks to the registry (and optionally the vector store)."""
    f = ScannedFile(
        path=Path(path),
        source_root=Path(source_root),
        file_type=file_type,
        size=sum(len(t) for t in texts),
        modified_at=modified_at,
        file_hash="hash-" + path,
    )
    chunks = [
        Chunk(text=t, chunk_index=i, token_count=estimate_tokens(t)) for i, t in enumerate(texts)
    ]
    doc_id = registry.upsert_document(f, "ok", None, chunks, title=title)
    chunk_ids = registry.get_chunk_ids(doc_id)
    if embed:
        metas = [
            {
                "doc_id": doc_id,
                "source_root": source_root,
                "file_type": file_type,
                "modified_at": modified_at,
            }
            for _ in texts
        ]
        vectors.add(chunk_ids, embedder.embed_texts(texts), metas)
    return doc_id, chunk_ids


def paths(results) -> list[str]:
    return [r.path for r in results]


def test_vector_leg_surfaces_semantic_match(registry, vectors, embedder):
    """A chunk sharing words with the query surfaces via the vector leg alone.

    FTS5 requires every query term, so 'feline' (absent from the corpus) makes
    the keyword leg miss; the bag-of-words fake embedder still scores the
    pet-grooming chunk highest on shared words.
    """
    add_doc(registry, vectors, embedder, "/corpus/pets.md", ["pets need regular grooming and care"])
    add_doc(registry, vectors, embedder, "/corpus/tax.md", ["quarterly tax filing deadlines"])
    add_doc(registry, vectors, embedder, "/corpus/git.md", ["rebasing branches in version control"])

    results = hybrid_search("feline pets grooming", make_settings(), registry, vectors, embedder)

    assert results, "expected at least one hit"
    assert results[0].path == "/corpus/pets.md"
    assert results[0].matched_by == {"vector"}


def test_keyword_leg_surfaces_rare_keyword_when_vectors_miss(registry, vectors, embedder):
    """An exact rare keyword is found via FTS5 even with no vector for its chunk."""
    add_doc(registry, vectors, embedder, "/corpus/a.md", ["notes about project planning"])
    add_doc(registry, vectors, embedder, "/corpus/b.md", ["meeting agenda and action items"])
    # The secret doc is registered in SQLite but its vector is never stored,
    # so the vector leg cannot possibly return it.
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/secret.md",
        ["the launch key is XK-42codeword and must stay private"],
        embed=False,
    )

    results = hybrid_search("XK-42codeword", make_settings(), registry, vectors, embedder)

    by_path = {r.path: r for r in results}
    assert "/corpus/secret.md" in by_path
    assert by_path["/corpus/secret.md"].matched_by == {"keyword"}


def test_rrf_ranks_both_leg_hit_above_single_leg_hits(registry, vectors, embedder):
    both_id, _ = add_doc(
        registry, vectors, embedder, "/corpus/both.md", ["alpha beta signals overview"]
    )
    add_doc(registry, vectors, embedder, "/corpus/vec-only.md", ["alpha waves in the brain"])
    # Keyword-only: contains both query terms but has no stored vector.
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/kw-only.md",
        ["appendix: alpha beta reference table"],
        embed=False,
    )

    results = hybrid_search("alpha beta", make_settings(), registry, vectors, embedder)

    assert results[0].doc_id == both_id
    assert results[0].matched_by == {"vector", "keyword"}
    assert results[0].score == 1.0
    result_paths = paths(results)
    assert "/corpus/vec-only.md" in result_paths
    assert "/corpus/kw-only.md" in result_paths


def test_filters_restrict_by_source_root_and_file_type(registry, vectors, embedder):
    add_doc(
        registry,
        vectors,
        embedder,
        "/root1/notes.md",
        ["kubernetes cluster deployment notes"],
        source_root="/root1",
        file_type="md",
    )
    add_doc(
        registry,
        vectors,
        embedder,
        "/root2/notes.txt",
        ["kubernetes cluster deployment notes"],
        source_root="/root2",
        file_type="txt",
    )

    settings = make_settings()

    unfiltered = hybrid_search("kubernetes deployment", settings, registry, vectors, embedder)
    assert set(paths(unfiltered)) == {"/root1/notes.md", "/root2/notes.txt"}

    by_root = hybrid_search(
        "kubernetes deployment", settings, registry, vectors, embedder, source_root="/root1"
    )
    assert paths(by_root) == ["/root1/notes.md"]

    by_type = hybrid_search(
        "kubernetes deployment", settings, registry, vectors, embedder, file_type="txt"
    )
    assert paths(by_type) == ["/root2/notes.txt"]

    both = hybrid_search(
        "kubernetes deployment",
        settings,
        registry,
        vectors,
        embedder,
        source_root="/root1",
        file_type="txt",
    )
    assert both == []


def test_date_filter_pushes_down_to_vector_leg(registry, vectors, embedder):
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/old.md",
        ["pets need regular grooming and care"],
        modified_at=1000.0,
    )
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/new.md",
        ["pets need regular grooming and care"],
        modified_at=2000.0,
    )

    results = hybrid_search(
        "feline pets grooming",
        make_settings(),
        registry,
        vectors,
        embedder,
        modified_after=1500.0,
    )

    assert paths(results) == ["/corpus/new.md"]
    assert results[0].matched_by == {"vector"}


def test_date_filter_applies_to_keyword_leg(registry, vectors, embedder):
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/old-keyword.md",
        ["datekeyword appears only in sqlite old"],
        embed=False,
        modified_at=1000.0,
    )
    add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/new-keyword.md",
        ["datekeyword appears only in sqlite new"],
        embed=False,
        modified_at=2000.0,
    )

    after = hybrid_search(
        "datekeyword",
        make_settings(),
        registry,
        vectors,
        embedder,
        modified_after=1500.0,
    )
    before = hybrid_search(
        "datekeyword",
        make_settings(),
        registry,
        vectors,
        embedder,
        modified_before=1500.0,
    )

    assert paths(after) == ["/corpus/new-keyword.md"]
    assert after[0].matched_by == {"keyword"}
    assert paths(before) == ["/corpus/old-keyword.md"]
    assert before[0].matched_by == {"keyword"}


def test_context_budget_truncates_results(registry, vectors, embedder):
    # Four matching chunks of ~100 tokens each (400 chars -> len // 4 = 100).
    text = ("solar panel efficiency " + "x" * 400)[:400]
    for i in range(4):
        add_doc(registry, vectors, embedder, f"/corpus/doc{i}.md", [text])

    settings = make_settings(top_k=10, max_context_tokens=250)
    results = hybrid_search("solar panel efficiency", settings, registry, vectors, embedder)

    assert 1 <= len(results) <= 2
    row_tokens = [
        registry.get_chunks([r.chunk_id])[0]["token_count"] for r in results
    ]
    assert sum(row_tokens) <= settings.max_context_tokens


def test_top_k_truncates_results(registry, vectors, embedder):
    for i in range(6):
        add_doc(registry, vectors, embedder, f"/corpus/doc{i}.md", [f"ocean currents study {i}"])

    settings = make_settings(top_k=2)
    results = hybrid_search("ocean currents study", settings, registry, vectors, embedder)

    assert len(results) == 2


def test_scores_normalized_to_unit_range(registry, vectors, embedder):
    add_doc(registry, vectors, embedder, "/corpus/a.md", ["red pandas eat bamboo"])
    add_doc(registry, vectors, embedder, "/corpus/b.md", ["bamboo forests of asia"])
    add_doc(registry, vectors, embedder, "/corpus/c.md", ["unrelated spreadsheet macros"])

    results = hybrid_search("red pandas bamboo", make_settings(), registry, vectors, embedder)

    assert len(results) >= 2
    assert results[0].score == 1.0
    assert all(0.0 < r.score <= 1.0 for r in results)
    assert results == sorted(results, key=lambda r: r.score, reverse=True)


def test_results_carry_provenance_metadata(registry, vectors, embedder):
    doc_id, chunk_ids = add_doc(
        registry,
        vectors,
        embedder,
        "/corpus/manual.md",
        ["install the turbine blade carefully"],
        title="Turbine Manual",
    )

    results = hybrid_search("turbine blade install", make_settings(), registry, vectors, embedder)

    top = results[0]
    assert top.chunk_id == chunk_ids[0]
    assert top.doc_id == doc_id
    assert top.path == "/corpus/manual.md"
    assert top.title == "Turbine Manual"
    assert top.text == "install the turbine blade carefully"
