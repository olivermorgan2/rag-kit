"""Indexing pipeline orchestration (PRD FR-2, FR-6, FR-10).

scan -> classify -> parse -> chunk -> embed -> store, with job history, cost
estimation, a compatibility fingerprint check, and a single-writer lock.

Cost estimation approximates tokens from file sizes (``bytes // 4``) instead of
parsing every file up front: parsing just to estimate would cost nearly as much
as indexing itself. The 4-bytes-per-token heuristic mirrors
``rag_kit.tokens.estimate_tokens`` and overestimates for container formats
(PDF/DOCX carry structure alongside text), which errs on the safe side for cost
disclosure. The ``semantic`` strategy also embeds sentences at chunking time
(FR-4/FR-6), roughly doubling the embedded tokens, so its estimate is doubled.

Per-file atomicity and convergence (success criterion 6): nothing is committed
for a file until parse + chunk + embed have all succeeded. Chunk ids are minted
here so the new vectors can be written BEFORE the registry transaction commits;
a crash between the two leaves the registry's old hash in place, so the next
run re-processes the file, and any orphaned vectors from the crashed attempt
match no registry row and are filtered out of search results. The collection
fingerprint is likewise only written after a run completes, so an interrupted
incompatible rebuild keeps failing loudly (instead of silently skipping files
whose vectors were dropped) until a rebuild finishes.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

from rag_kit.chunkers import fingerprint_for
from rag_kit.chunkers.base import Chunker
from rag_kit.config import Settings
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.parsers import get_parser
from rag_kit.parsers.base import ParseError
from rag_kit.scanner import classify_changes, scan_roots
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry
from rag_kit.tokens import estimate_tokens
from rag_kit.types import FileChange, ScannedFile

#: Providers that run without a paid API; their estimated cost is always $0.
FREE_PROVIDERS = ("fake", "local")

#: Module-level single-writer lock: at most one indexing job per process (FR-10).
_RUN_LOCK = threading.Lock()

ProgressCallback = Callable[[dict], None]


class IncompatibleCollectionError(RuntimeError):
    """The stored collection fingerprint does not match the current configuration."""


class JobAlreadyRunningError(RuntimeError):
    """A second indexing job was requested while one is active (FR-10)."""


@contextmanager
def writer_lock():
    """Acquire the process-wide single-writer lock without blocking.

    Every operation that mutates the index (index runs, folder removal,
    collection deletion) must hold this lock so it cannot interleave with a
    running job. Raises JobAlreadyRunningError when the lock is held.
    """
    if not _RUN_LOCK.acquire(blocking=False):
        raise JobAlreadyRunningError(
            "An indexing job is already running; only one job may run at a time. "
            "Retry when the active job finishes."
        )
    try:
        yield
    finally:
        _RUN_LOCK.release()


@dataclass
class IndexPlan:
    """A dry-run of an indexing job: per-category file lists plus cost estimate.

    ``estimated_tokens`` is approximated from file sizes (bytes // 4) — see the
    module docstring for why parsing up front is deliberately avoided.
    """

    new: list[ScannedFile] = field(default_factory=list)
    modified: list[ScannedFile] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: list[ScannedFile] = field(default_factory=list)
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    full_rebuild: bool = False


class Indexer:
    """Orchestrates the ingestion pipeline over the watched folders."""

    def __init__(
        self,
        settings: Settings,
        registry: SqliteRegistry,
        vectors: ChromaVectorStore,
        embedder: EmbeddingProvider,
        chunker: Chunker,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.vectors = vectors
        self.embedder = embedder
        self.chunker = chunker

    # ------------------------------------------------------------------ #
    # planning (FR-2 + FR-6)
    # ------------------------------------------------------------------ #

    def plan(self, full_rebuild: bool = False) -> IndexPlan:
        """Scan all watched folders, classify changes, and estimate cost.

        With ``full_rebuild`` the estimate covers unchanged files too, since a
        rebuild re-embeds everything; the category lists stay honest either way.
        """
        roots = self.registry.list_watched_folders()
        scanned = scan_roots(roots, self.settings)
        known = self.registry.get_document_state()
        changes = classify_changes(scanned, known)

        new = changes[FileChange.NEW]
        modified = changes[FileChange.MODIFIED]
        unchanged = changes[FileChange.UNCHANGED]
        deleted = changes[FileChange.DELETED]

        to_embed = new + modified + (unchanged if full_rebuild else [])
        estimated_tokens = sum(f.size // 4 for f in to_embed)
        if self.settings.chunking_strategy == "semantic":
            estimated_tokens *= 2  # semantic chunking embeds sentences too (FR-6)

        estimated_cost_usd = 0.0
        if self.settings.embedding_provider not in FREE_PROVIDERS:
            per_token = self.settings.embedding_price_per_mtok / 1_000_000
            estimated_cost_usd = estimated_tokens * per_token

        return IndexPlan(
            new=new,
            modified=modified,
            deleted=deleted,
            unchanged=unchanged,
            estimated_tokens=estimated_tokens,
            estimated_cost_usd=estimated_cost_usd,
            full_rebuild=full_rebuild,
        )

    # ------------------------------------------------------------------ #
    # running (FR-10)
    # ------------------------------------------------------------------ #

    def run(
        self,
        plan: IndexPlan | None = None,
        full_rebuild: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> dict:
        """Execute an indexing job; returns the per-category counts.

        Raises JobAlreadyRunningError if another job holds the single-writer
        lock, and IncompatibleCollectionError if the embedding/chunking
        configuration no longer matches the collection (unless full_rebuild).
        """
        with writer_lock():
            return self._run_locked(plan, full_rebuild, on_progress)

    def _run_locked(
        self,
        plan: IndexPlan | None,
        full_rebuild: bool,
        on_progress: ProgressCallback | None,
    ) -> dict:
        self._check_compatibility(full_rebuild)

        if plan is None:
            plan = self.plan(full_rebuild=full_rebuild)
        full_rebuild = full_rebuild or plan.full_rebuild

        to_index: list[tuple[ScannedFile, str]] = [(f, "new") for f in plan.new]
        to_index += [(f, "modified") for f in plan.modified]
        if full_rebuild:
            # A rebuild reprocesses unchanged files; count them as modified.
            to_index += [(f, "modified") for f in plan.unchanged]

        counts = {
            "new": 0,
            "modified": 0,
            "deleted": 0,
            "failed": 0,
            "skipped": 0 if full_rebuild else len(plan.unchanged),
            "chunks": 0,
            "actual_tokens": 0,
        }
        total = len(to_index) + len(plan.deleted)
        done = 0

        run_id = self.registry.start_run(plan.estimated_tokens)
        status = "completed"
        try:
            for f, category in to_index:
                self._index_file(f, category, counts)
                done += 1
                _emit(on_progress, "index", str(f.path), done, total)

            for path in plan.deleted:
                doc_id, chunk_ids = self.registry.tombstone_document(path)
                if doc_id:
                    self.vectors.delete(chunk_ids)
                    counts["deleted"] += 1
                done += 1
                _emit(on_progress, "delete", path, done, total)

            # Record the fingerprint only once the run has completed: writing
            # it up front would let an interrupted incompatible rebuild pass
            # the next incremental check while vectors are still missing.
            self.registry.set_collection_fingerprint(**self._expected_fingerprint())
        except BaseException:
            status = "failed"
            raise
        finally:
            self.registry.finish_run(run_id, status, counts, counts["actual_tokens"])
        return counts

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #

    def _expected_fingerprint(self) -> dict:
        return {
            "provider": self.embedder.provider_name(),
            "model": self.embedder.model_name(),
            "dimension": self.embedder.dimension(),
            "chunking": fingerprint_for(
                self.settings.chunking_strategy,
                self.settings.chunk_target_tokens,
                self.settings.chunk_overlap_tokens,
            ),
        }

    def _check_compatibility(self, full_rebuild: bool) -> None:
        """Compare config to the stored collection fingerprint (PRD FR-4/FR-5).

        Any mismatch aborts unless this is a full rebuild. The fingerprint
        itself is written by _run_locked only after the run completes, so a
        rebuild that is interrupted keeps failing this check on incremental
        re-runs instead of silently skipping files whose vectors were dropped.
        """
        message = self.compatibility_error()
        if message is not None:
            if not full_rebuild:
                raise IncompatibleCollectionError(message)
            # Every stored vector is invalid under the new configuration, and Chroma
            # pins a collection's dimension at first insert, so start vectors fresh.
            self._reset_vectors()

    def compatibility_error(self) -> str | None:
        """Return a compatibility mismatch message without mutating the collection."""
        expected = self._expected_fingerprint()
        stored = self.registry.get_collection_fingerprint()
        if stored is not None and stored != expected:
            return (
                "The embedding/chunking configuration has changed since this collection "
                f"was indexed (stored {stored}, current {expected}). A full rebuild is "
                "required: re-run with full_rebuild=True."
            )
        return None

    def _reset_vectors(self) -> None:
        """Drop and recreate the vector collection for an incompatible rebuild.

        The VectorStore protocol has no reset operation (a contract gap: deleting
        ids cannot change Chroma's fixed per-collection dimension), so this ducks
        into the concrete ChromaVectorStore when no ``reset`` method exists.
        """
        reset = getattr(self.vectors, "reset", None)
        if callable(reset):
            reset()
            return
        client = getattr(self.vectors, "_client", None)
        collection = getattr(self.vectors, "_collection", None)
        if client is None or collection is None:  # unknown store: nothing safe to do
            return
        name = collection.name
        client.delete_collection(name)
        self.vectors._collection = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def _index_file(self, f: ScannedFile, category: str, counts: dict) -> None:
        """Parse, chunk, embed, and commit one file; parse failures never abort."""
        path = str(f.path)
        # Reuse the existing doc_id (live or tombstoned) so it stays stable and
        # stale vectors can be cleared; new paths mint one now so the vector
        # metadata can be written before the registry commit.
        doc_id = self.registry.resolve_doc_id(path) or str(uuid.uuid4())
        old_chunk_ids = self.registry.get_chunk_ids(doc_id)

        try:
            parser = get_parser(f.file_type)
            if parser is None:
                raise ParseError(f"No parser registered for file type {f.file_type!r}")
            parsed = parser.parse(f.path)
        except ParseError as exc:
            # FR-3: record per-file failure (replacing any stale chunks) and continue.
            self.registry.upsert_document(
                f, parse_status="failed", parse_error=str(exc), chunks=[], doc_id=doc_id
            )
            self.vectors.delete(old_chunk_ids)
            counts["failed"] += 1
            return

        chunks = self.chunker.chunk(parsed)
        texts = [c.text for c in chunks]
        # The provider batches internally (settings.embedding_batch_size) and
        # retries with backoff; a permanent EmbeddingError aborts the run before
        # anything for this file is committed, so a re-run converges.
        vectors = self.embedder.embed_texts(texts) if texts else []

        # Convergence ordering: write the new vectors (under freshly minted
        # chunk ids) BEFORE the registry commit. A crash between the two leaves
        # the registry's old hash in place, so the file is re-processed on the
        # next run; orphaned vectors from the crashed attempt match no registry
        # row and are filtered out of search results.
        new_chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {
                "doc_id": doc_id,
                "path": path,
                "source_root": str(f.source_root),
                "file_type": f.file_type,
                "modified_at": f.modified_at,
            }
            for _ in new_chunk_ids
        ]
        self.vectors.add(new_chunk_ids, vectors, metadatas)
        self.registry.upsert_document(
            f,
            parse_status="ok",
            parse_error=None,
            chunks=chunks,
            title=parsed.title,
            doc_id=doc_id,
            chunk_ids=new_chunk_ids,
        )
        self.vectors.delete(old_chunk_ids)  # clear stale vectors (modified / rebuild)

        counts[category] += 1
        counts["chunks"] += len(chunks)
        counts["actual_tokens"] += sum(
            c.token_count or estimate_tokens(c.text) for c in chunks
        )


def _emit(on_progress: ProgressCallback | None, phase: str, path: str, done: int, total: int):
    if on_progress is not None:
        on_progress({"phase": phase, "path": path, "done": done, "total": total})
