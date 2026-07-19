"""End-to-end tests for the indexing pipeline (rag_kit/indexer.py).

Uses the deterministic FakeEmbeddings provider with a real SqliteRegistry and a
real ChromaVectorStore over tmp_path, per the PRD's no-API-secrets test policy.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from rag_kit.chunkers import get_chunker
from rag_kit.config import Settings
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.indexer import (
    Indexer,
    IncompatibleCollectionError,
    IndexPlan,
    JobAlreadyRunningError,
)
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry


def make_indexer(tmp_path: Path, docs_dir: Path, embedder=None) -> Indexer:
    settings = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="fake",
        chunking_strategy="sentence",
        chunk_target_tokens=800,
        chunk_overlap_tokens=0,
    )
    registry = SqliteRegistry(tmp_path / "data" / "registry.db")
    vectors = ChromaVectorStore(tmp_path / "data" / "chroma")
    embedder = embedder or FakeEmbeddings()
    chunker = get_chunker(settings.chunking_strategy, settings.chunk_target_tokens)
    registry.add_watched_folder(str(docs_dir), "", "")
    return Indexer(settings, registry, vectors, embedder, chunker)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def bump_mtime(path: Path, seconds: float = 10.0) -> None:
    """Push mtime forward so change classification cannot mistake it for unchanged."""
    st = path.stat()
    os.utime(path, (st.st_atime, st.st_mtime + seconds))


# --------------------------------------------------------------------------- #
# initial index
# --------------------------------------------------------------------------- #


def test_initial_index(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "alpha.md", "# Alpha\n\nAlpha document about apples and orchards.")
    write(docs / "beta.txt", "Beta file. It talks about bees and honey production.")

    idx = make_indexer(tmp_path, docs)
    events: list[dict] = []
    plan = idx.plan()

    assert len(plan.new) == 2
    assert plan.modified == [] and plan.deleted == [] and plan.unchanged == []
    assert plan.estimated_tokens > 0
    assert plan.estimated_cost_usd == 0.0  # fake provider is free

    counts = idx.run(plan=plan, on_progress=events.append)

    assert counts["new"] == 2
    assert counts["modified"] == 0
    assert counts["deleted"] == 0
    assert counts["failed"] == 0
    assert counts["skipped"] == 0
    assert counts["chunks"] >= 2
    assert counts["actual_tokens"] > 0

    # vectors, registry rows, and run history all agree
    assert idx.vectors.count() == counts["chunks"]
    assert len(idx.registry.list_documents(status="ok")) == 2
    runs = idx.registry.list_runs()
    assert runs[0]["status"] == "completed"
    assert runs[0]["estimated_tokens"] == plan.estimated_tokens
    assert runs[0]["actual_tokens"] == counts["actual_tokens"]
    assert runs[0]["counts"]["new"] == 2

    # first run recorded the collection fingerprint
    fp = idx.registry.get_collection_fingerprint()
    assert fp is not None and fp["provider"] == "fake"

    # progress events: one per file, with monotonically increasing done
    assert len(events) == 2
    assert [e["done"] for e in events] == [1, 2]
    assert all(e["total"] == 2 and e["phase"] == "index" for e in events)
    assert {e["path"] for e in events} == {str(docs / "alpha.md"), str(docs / "beta.txt")}


# --------------------------------------------------------------------------- #
# incremental: modify one, add one, delete one, keep one unchanged
# --------------------------------------------------------------------------- #


def test_incremental_index(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    keep = write(docs / "keep.md", "Kept file about mountains and rivers.")
    change = write(docs / "change.md", "Original text about oceans.")
    remove = write(docs / "remove.txt", "Doomed file about deserts.")

    idx = make_indexer(tmp_path, docs)
    idx.run()
    assert idx.vectors.count() == 3  # one chunk per small file

    # modify one, add one, delete one; keep.md untouched
    change.write_text("Rewritten text about oceans, tides, and currents.")
    bump_mtime(change)
    write(docs / "added.txt", "Brand new file about forests.")
    remove.unlink()

    counts = idx.run()

    assert counts["new"] == 1
    assert counts["modified"] == 1
    assert counts["deleted"] == 1
    assert counts["failed"] == 0
    assert counts["skipped"] == 1
    assert counts["chunks"] == 2  # only the new + modified files were re-chunked

    # registry: 3 live docs, tombstoned file excluded
    live = idx.registry.list_documents()
    assert {Path(d["path"]).name for d in live} == {"keep.md", "change.md", "added.txt"}

    # vector store: stale vectors for modified/deleted files are gone
    assert idx.vectors.count() == 3

    # a third run with nothing changed skips everything
    counts = idx.run()
    assert counts == {
        "new": 0,
        "modified": 0,
        "deleted": 0,
        "failed": 0,
        "skipped": 3,
        "chunks": 0,
        "actual_tokens": 0,
    }
    _ = keep  # silence unused-variable linters


# --------------------------------------------------------------------------- #
# parse-failure isolation
# --------------------------------------------------------------------------- #


def test_parse_failure_does_not_abort_run(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "good.md", "A perfectly fine markdown file about gardens.")
    corrupt = docs / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4 this is not really a pdf \x00\x01\x02")

    idx = make_indexer(tmp_path, docs)
    counts = idx.run()

    assert counts["failed"] == 1
    assert counts["new"] == 1  # the good file still indexed
    assert idx.vectors.count() == counts["chunks"] >= 1

    failed = idx.registry.list_documents(status="failed")
    assert len(failed) == 1
    assert Path(failed[0]["path"]).name == "corrupt.pdf"
    assert failed[0]["parse_error"]

    runs = idx.registry.list_runs()
    assert runs[0]["status"] == "completed"


# --------------------------------------------------------------------------- #
# compatibility fingerprint
# --------------------------------------------------------------------------- #


def test_fingerprint_mismatch_requires_full_rebuild(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "doc.md", "Fingerprint test document about lighthouses.")

    idx = make_indexer(tmp_path, docs)
    idx.run()

    # New embedder with a different model name + dimension against the same stores.
    idx2 = Indexer(
        idx.settings, idx.registry, idx.vectors, FakeEmbeddings(dimension=16), idx.chunker
    )
    message = idx2.compatibility_error()
    assert message is not None
    assert "full rebuild" in message.lower()
    with pytest.raises(IncompatibleCollectionError, match="full rebuild"):
        idx2.run()

    # full_rebuild bypasses the check, reprocesses everything, rewrites the fingerprint
    counts = idx2.run(full_rebuild=True)
    assert counts["modified"] == 1 and counts["skipped"] == 0
    fp = idx.registry.get_collection_fingerprint()
    assert fp is not None and fp["dimension"] == 16 and fp["model"] == "fake-bow-16"

    # subsequent compatible run succeeds
    assert idx2.run()["skipped"] == 1
    assert idx2.compatibility_error() is None


def test_compatibility_error_is_none_before_indexing(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "doc.md", "Unindexed document about compatibility.")
    idx = make_indexer(tmp_path, docs)

    assert idx.compatibility_error() is None


# --------------------------------------------------------------------------- #
# single-writer lock
# --------------------------------------------------------------------------- #


class GatedEmbeddings(FakeEmbeddings):
    """FakeEmbeddings that blocks in embed_texts until released, to hold the lock."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.entered.set()
        assert self.release.wait(timeout=30), "test never released the gated embedder"
        return super().embed_texts(texts)


def test_concurrent_run_rejected(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "doc.md", "Lock test document about semaphores.")

    gated = GatedEmbeddings()
    idx = make_indexer(tmp_path, docs, embedder=gated)

    result: dict = {}
    errors: list[BaseException] = []

    def first_run() -> None:
        try:
            result.update(idx.run())
        except BaseException as exc:  # pragma: no cover - surfaced via join below
            errors.append(exc)

    thread = threading.Thread(target=first_run)
    thread.start()
    try:
        assert gated.entered.wait(timeout=30), "first run never reached embedding"
        with pytest.raises(JobAlreadyRunningError):
            idx.run()
    finally:
        gated.release.set()
        thread.join(timeout=30)

    assert not thread.is_alive()
    assert not errors
    assert result["new"] == 1


# --------------------------------------------------------------------------- #
# plan details
# --------------------------------------------------------------------------- #


def test_plan_estimates_and_categories(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    a = write(docs / "a.txt", "x" * 400)  # 400 bytes -> ~100 tokens
    write(docs / "b.txt", "y" * 800)  # 800 bytes -> ~200 tokens

    idx = make_indexer(tmp_path, docs)
    plan = idx.plan()
    assert plan.estimated_tokens == 400 // 4 + 800 // 4
    idx.run(plan=plan)

    a.write_text("z" * 200)
    bump_mtime(a)
    plan = idx.plan()
    assert [f.path for f in plan.modified] == [a]
    assert len(plan.unchanged) == 1
    assert plan.estimated_tokens == 200 // 4  # only the modified file is re-embedded

    # a paid provider prices the same plan by embedding_price_per_mtok
    idx.settings.embedding_provider = "openai_compatible"
    priced = idx.plan()
    expected = priced.estimated_tokens / 1_000_000 * idx.settings.embedding_price_per_mtok
    assert priced.estimated_cost_usd == pytest.approx(expected)
    idx.settings.embedding_provider = "fake"

    # a full-rebuild plan covers unchanged files too
    rebuild_plan = idx.plan(full_rebuild=True)
    assert rebuild_plan.estimated_tokens == 200 // 4 + 800 // 4
    assert isinstance(rebuild_plan, IndexPlan) and rebuild_plan.full_rebuild


# --------------------------------------------------------------------------- #
# convergence after interruption (success criterion 6)
# --------------------------------------------------------------------------- #


class ExplodingEmbeddings(FakeEmbeddings):
    """FakeEmbeddings that fails after N embed_texts calls (simulated crash)."""

    def __init__(self, dimension: int = 32, fail_after: int = 1) -> None:
        super().__init__(dimension=dimension)
        self.calls = 0
        self.fail_after = fail_after

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls > self.fail_after:
            raise RuntimeError("synthetic embedding failure")
        return super().embed_texts(texts)


def test_interrupted_incompatible_rebuild_converges(tmp_path: Path) -> None:
    """A rebuild that dies after resetting vectors must not pass later
    incremental fingerprint checks (which would silently skip files whose
    vectors were dropped); it must keep demanding a rebuild until one finishes.
    """
    docs = tmp_path / "docs"
    write(docs / "a.md", "First document about anchors and harbors.")
    write(docs / "b.md", "Second document about beacons and lighthouses.")

    idx = make_indexer(tmp_path, docs)
    idx.run()
    total_vectors = idx.vectors.count()
    assert total_vectors == 2

    # Change the embedding model (rebuild required) and crash after one file.
    exploding = ExplodingEmbeddings(dimension=16, fail_after=1)
    idx2 = Indexer(idx.settings, idx.registry, idx.vectors, exploding, idx.chunker)
    with pytest.raises(RuntimeError, match="synthetic"):
        idx2.run(full_rebuild=True)
    assert idx.registry.list_runs()[0]["status"] == "failed"

    # The fingerprint was NOT rewritten by the failed rebuild, so an
    # incremental re-run refuses to skip the files whose vectors are missing…
    idx3 = Indexer(
        idx.settings, idx.registry, idx.vectors, FakeEmbeddings(dimension=16), idx.chunker
    )
    with pytest.raises(IncompatibleCollectionError, match="full rebuild"):
        idx3.run()

    # …and repeating the full rebuild converges to a complete, consistent index.
    counts = idx3.run(full_rebuild=True)
    assert counts["failed"] == 0
    assert idx.vectors.count() == total_vectors
    fp = idx.registry.get_collection_fingerprint()
    assert fp is not None and fp["dimension"] == 16


def test_crash_between_vector_and_registry_writes_converges(tmp_path: Path) -> None:
    """If the process dies after embedding but before the registry commit,
    nothing is recorded for the file and the next run re-processes it."""
    docs = tmp_path / "docs"
    write(docs / "a.md", "Document about anchors and moorings.")
    idx = make_indexer(tmp_path, docs)

    real_add = idx.vectors.add

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic vector-store failure")

    idx.vectors.add = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="synthetic"):
        idx.run()
    idx.vectors.add = real_add  # type: ignore[method-assign]

    # The registry never committed the file, so the re-run picks it up again.
    counts = idx.run()
    assert counts["new"] == 1
    assert counts["skipped"] == 0
    assert idx.vectors.count() == counts["chunks"] >= 1
    assert len(idx.registry.list_documents(status="ok")) == 1


# --------------------------------------------------------------------------- #
# delete collection (FR-10)
# --------------------------------------------------------------------------- #


def test_delete_collection_wipes_index_but_keeps_folders(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write(docs / "a.md", "Document about anchors.")
    idx = make_indexer(tmp_path, docs)
    idx.run()
    assert idx.vectors.count() > 0

    idx.vectors.reset()
    idx.registry.delete_collection()

    assert idx.vectors.count() == 0
    assert idx.registry.list_documents() == []
    assert idx.registry.list_runs() == []
    assert idx.registry.get_collection_fingerprint() is None
    assert idx.registry.list_watched_folders() != []  # source roots survive

    # the collection can be rebuilt from scratch afterwards
    counts = idx.run()
    assert counts["new"] == 1
    assert idx.vectors.count() == counts["chunks"]
