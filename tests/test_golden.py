"""Golden-corpus retrieval tests (PRD success criterion 3, "Repository requirements").

Indexes the bundled sample corpus in examples/corpus/ with the deterministic
FakeEmbeddings provider and the default sentence chunker into tmp stores, then
asserts that known queries return the expected source file within the top-3
hybrid results. Each query leans on vocabulary that appears in exactly one
corpus document, so the bag-of-words fake embedder and the FTS5 keyword leg
both retrieve reliably without an API key.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_kit.chunkers import get_chunker
from rag_kit.config import Settings
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.indexer import Indexer
from rag_kit.search import hybrid_search
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry

CORPUS_DIR = Path(__file__).resolve().parent.parent / "examples" / "corpus"

CORPUS_FILES = {
    "onboarding.md",
    "security-policy.md",
    "remote-work.txt",
    "expense-guide.md",
    "product-faq.txt",
    "architecture-notes.docx",
    "roadmap.pdf",
}

# (query, expected file) — each query's distinctive words occur in exactly one document.
GOLDEN_QUERIES = [
    ("buddy program laptop provisioning orientation", "onboarding.md"),
    ("passphrase rules phishing reporting", "security-policy.md"),
    ("coworking stipend timezone overlap", "remote-work.txt"),
    ("per diem receipts reimbursement", "expense-guide.md"),
    ("Glowcast subscription refund", "product-faq.txt"),
    ("Streamforge event bus microservices", "architecture-notes.docx"),
    ("Aurora release milestones", "roadmap.pdf"),
]


@pytest.fixture(scope="module")
def kit(tmp_path_factory: pytest.TempPathFactory) -> Indexer:
    """Index examples/corpus once per module into throwaway stores."""
    data_dir = tmp_path_factory.mktemp("golden-data")
    settings = Settings(
        data_dir=data_dir,
        embedding_provider="fake",
        chunking_strategy="sentence",
        chunk_target_tokens=800,
        chunk_overlap_tokens=0,
    )
    registry = SqliteRegistry(data_dir / "registry.db")
    vectors = ChromaVectorStore(data_dir / "chroma")
    embedder = FakeEmbeddings()
    chunker = get_chunker(settings.chunking_strategy, settings.chunk_target_tokens)
    registry.add_watched_folder(str(CORPUS_DIR), "", "")

    indexer = Indexer(settings, registry, vectors, embedder, chunker)
    counts = indexer.run()
    assert counts["failed"] == 0, "sample corpus must index without parse failures"
    assert counts["new"] == len(CORPUS_FILES)
    return indexer


def search(kit: Indexer, query: str):
    return hybrid_search(query, kit.settings, kit.registry, kit.vectors, kit.embedder)


# --------------------------------------------------------------------------- #
# corpus sanity
# --------------------------------------------------------------------------- #


def test_corpus_files_present() -> None:
    assert {p.name for p in CORPUS_DIR.iterdir() if not p.name.startswith(".")} == CORPUS_FILES


def test_corpus_indexes_cleanly(kit: Indexer) -> None:
    docs = kit.registry.list_documents(status="ok")
    assert {Path(d["path"]).name for d in docs} == CORPUS_FILES
    assert kit.vectors.count() >= len(CORPUS_FILES)


# --------------------------------------------------------------------------- #
# golden retrieval
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("query", "expected_file"), GOLDEN_QUERIES)
def test_golden_query_hits_expected_file_in_top_3(
    kit: Indexer, query: str, expected_file: str
) -> None:
    results = search(kit, query)
    assert results, f"no results for {query!r}"
    top3_files = [Path(r.path).name for r in results[:3]]
    assert expected_file in top3_files, (
        f"{query!r}: expected {expected_file} in top-3, got {top3_files}"
    )


def test_exact_keyword_query_proves_fts_leg(kit: Indexer) -> None:
    """'Ledgerly' occurs verbatim only in expense-guide.md; the FTS5 keyword leg
    must surface it and be credited in matched_by."""
    results = search(kit, "Ledgerly")
    assert results
    top = results[0]
    assert Path(top.path).name == "expense-guide.md"
    assert "keyword" in top.matched_by


def test_results_carry_provenance(kit: Indexer) -> None:
    """Golden results expose the provenance fields the UI depends on (FR-9)."""
    results = search(kit, "Streamforge event bus microservices")
    assert results
    top = results[0]
    assert Path(top.path).name == "architecture-notes.docx"
    assert top.title == "Lumenmark Architecture Notes"
    assert top.text.strip()
    assert 0.0 < top.score <= 1.0
    assert top.matched_by <= {"vector", "keyword"}
