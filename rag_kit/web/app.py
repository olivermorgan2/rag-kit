"""FastAPI web layer (PRD FR-9, FR-10, and the UI requirements).

Server-rendered Jinja templates with a small amount of inline, dependency-free
JavaScript (a fetch-based progress poller). No CDN assets — the UI works with
no network access beyond the configured embedding endpoint.

Services (registry, vector store, embedder, chunker, indexer) are wired lazily
via :class:`RagKitState` so that simply importing or constructing the app never
touches the data directory or requires an API key. Long-running index jobs run
in a background thread managed by :class:`JobManager`; ``GET /index/status``
exposes their progress as JSON for the inline poller.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from rag_kit.chunkers import STRATEGIES, get_chunker
from rag_kit.chunkers.base import Chunker
from rag_kit.chat import answer_turn_stream
from rag_kit.config import Settings
from rag_kit.embeddings import get_provider
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.indexer import Indexer, JobAlreadyRunningError, writer_lock
from rag_kit.llm.base import ChatProvider
from rag_kit.llm.openai_compatible import OpenAICompatibleChat
from rag_kit.parsers import SUPPORTED_TYPES
from rag_kit.search import hybrid_search
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry

_TEMPLATES_DIR = Path(__file__).parent / "templates"

_SNIPPET_CHARS = 400


class RagKitState:
    """Lazily-constructed shared services, hung off ``app.state.ragkit``.

    Each service is built on first access (under a lock — FastAPI handlers run
    on a thread pool) so the app can start without a data directory, an API
    key, or a Chroma collection existing yet.
    """

    def __init__(self, settings: Settings, chat_provider: ChatProvider | None = None) -> None:
        self.settings = settings
        self.jobs = JobManager()
        self._lock = threading.Lock()
        self._registry: SqliteRegistry | None = None
        self._vectors: ChromaVectorStore | None = None
        self._embedder: EmbeddingProvider | None = None
        self._chunker: Chunker | None = None
        self._indexer: Indexer | None = None
        # When provided, used directly; otherwise built lazily on first access.
        self._chat_provider: ChatProvider | None = chat_provider

    @property
    def registry(self) -> SqliteRegistry:
        with self._lock:
            if self._registry is None:
                self._registry = SqliteRegistry(self.settings.data_dir / "registry.db")
                overrides: dict = {}
                chunking_strategy = self._registry.get_setting("chunking_strategy")
                chunk_target_tokens = self._registry.get_setting("chunk_target_tokens")
                if chunking_strategy:
                    overrides["chunking_strategy"] = chunking_strategy
                if chunk_target_tokens:
                    overrides["chunk_target_tokens"] = int(chunk_target_tokens)
                if overrides:
                    self.settings = self.settings.model_copy(update=overrides)
            return self._registry

    @property
    def vectors(self) -> ChromaVectorStore:
        with self._lock:
            if self._vectors is None:
                self._vectors = ChromaVectorStore(self.settings.data_dir / "chroma")
            return self._vectors

    @property
    def embedder(self) -> EmbeddingProvider:
        with self._lock:
            if self._embedder is None:
                self._embedder = get_provider(self.settings)
            return self._embedder

    @property
    def chunker(self) -> Chunker:
        embedder = self.embedder  # built outside the lock (embedder takes the same lock)
        with self._lock:
            if self._chunker is None:
                self._chunker = get_chunker(
                    self.settings.chunking_strategy,
                    self.settings.chunk_target_tokens,
                    self.settings.chunk_overlap_tokens,
                    embedder=embedder,
                )
            return self._chunker

    @property
    def indexer(self) -> Indexer:
        registry, vectors = self.registry, self.vectors
        embedder, chunker = self.embedder, self.chunker
        with self._lock:
            if self._indexer is None:
                self._indexer = Indexer(self.settings, registry, vectors, embedder, chunker)
            return self._indexer

    @property
    def chat_provider(self) -> ChatProvider:
        with self._lock:
            if self._chat_provider is None:
                self._chat_provider = OpenAICompatibleChat(
                    base_url=self.settings.chat_base_url,
                    model=self.settings.chat_model,
                    api_key=self.settings.resolve_api_key(),
                )
            return self._chat_provider

    def apply_chunking_settings(self, strategy: str, target_tokens: int) -> None:
        registry = self.registry
        registry.set_setting("chunking_strategy", strategy)
        registry.set_setting("chunk_target_tokens", str(target_tokens))
        with self._lock:
            self.settings = self.settings.model_copy(
                update={
                    "chunking_strategy": strategy,
                    "chunk_target_tokens": target_tokens,
                }
            )
            self._chunker = None
            self._indexer = None


class JobManager:
    """Tracks the single background indexing job (FR-10: one job at a time)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state: dict = {"status": "idle"}

    def start(self, runner, full_rebuild: bool = False) -> None:
        """Launch ``runner(on_progress)`` in a background thread.

        Raises JobAlreadyRunningError if a job is still active.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise JobAlreadyRunningError(
                    "An indexing job is already running; only one job may run at a time. "
                    "Retry when the active job finishes."
                )
            self._state = {
                "status": "running",
                "full_rebuild": full_rebuild,
                "started_at": time.time(),
                "finished_at": None,
                "phase": "starting",
                "path": "",
                "done": 0,
                "total": 0,
                "counts": None,
                "error": None,
            }
            self._thread = threading.Thread(
                target=self._run, args=(runner,), name="ragkit-index-job", daemon=True
            )
            self._thread.start()

    def _run(self, runner) -> None:
        try:
            counts = runner(self._on_progress)
        except Exception as exc:  # surface any failure (incl. JobAlreadyRunningError)
            with self._lock:
                self._state.update(
                    status="failed", error=str(exc), finished_at=time.time()
                )
            return
        with self._lock:
            self._state.update(
                status="completed", counts=counts, finished_at=time.time()
            )

    def _on_progress(self, event: dict) -> None:
        with self._lock:
            self._state.update(
                phase=event.get("phase", ""),
                path=event.get("path", ""),
                done=event.get("done", 0),
                total=event.get("total", 0),
            )

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)


def _snippet(text: str, query: str, limit: int = _SNIPPET_CHARS) -> str:
    """Excerpt around the first occurrence of a query term (FR-9 matched region)."""
    if len(text) <= limit:
        return text
    lower = text.lower()
    pos = -1
    for term in query.lower().split():
        pos = lower.find(term)
        if pos >= 0:
            break
    if pos < 0:
        return text[:limit].rstrip() + "…"
    start = max(0, pos - limit // 4)
    end = min(len(text), start + limit)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


def _format_ts(value: float | None) -> str:
    if not value:
        return "—"
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _parse_date(value: str) -> float | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").timestamp()


def create_app(
    settings: Settings | None = None,
    chat_provider: ChatProvider | None = None,
) -> FastAPI:
    """Build the rag-kit web application around a Settings instance.

    ``chat_provider`` (when passed) is used directly by ``RagKitState`` instead
    of lazily building an ``OpenAICompatibleChat``; tests pass a ``FakeChat``
    this way. Production callers (e.g. ``rag_kit.__main__``) need no change —
    the parameter defaults to ``None`` and the provider is built on demand.
    """
    settings = settings or Settings()
    app = FastAPI(title="rag-kit", docs_url=None, redoc_url=None)
    state = RagKitState(settings, chat_provider=chat_provider)
    app.state.ragkit = state

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    templates.env.globals["settings"] = settings
    templates.env.filters["ts"] = _format_ts

    @app.exception_handler(JobAlreadyRunningError)
    async def _job_conflict(request: Request, exc: JobAlreadyRunningError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"error": str(exc)})

    # ------------------------------------------------------------------ #
    # Search (FR-8 / FR-9)
    # ------------------------------------------------------------------ #

    @app.get("/")
    async def search_page(
        request: Request,
        q: str = "",
        source_root: str = "",
        file_type: str = "",
        modified_after: str = "",
        modified_before: str = "",
    ):
        folders = state.registry.list_watched_folders()
        results: list[dict] = []
        error: str | None = None
        query = q.strip()
        if query:
            try:
                modified_after_ts = _parse_date(modified_after)
                modified_before_ts = _parse_date(modified_before)
                hits = hybrid_search(
                    query,
                    state.settings,
                    state.registry,
                    state.vectors,
                    state.embedder,
                    source_root=source_root or None,
                    file_type=file_type or None,
                    modified_after=modified_after_ts,
                    modified_before=modified_before_ts,
                )
                rows = {
                    row["chunk_id"]: row
                    for row in state.registry.get_chunks([h.chunk_id for h in hits])
                }
                for rank, h in enumerate(hits, start=1):
                    row = rows.get(h.chunk_id, {})
                    results.append(
                        {
                            "rank": rank,
                            "chunk_id": h.chunk_id,
                            "doc_id": h.doc_id,
                            "path": h.path,
                            "title": h.title,
                            "heading": h.heading,
                            "score": h.score,
                            "matched_by": sorted(h.matched_by),
                            "snippet": _snippet(h.text, query),
                            "text": h.text,
                            "chunk_index": row.get("chunk_index"),
                            "page": row.get("page"),
                            "start_offset": row.get("start_offset"),
                            "end_offset": row.get("end_offset"),
                            "token_count": row.get("token_count"),
                        }
                    )
            except Exception as exc:
                error = str(exc)
        return templates.TemplateResponse(
            request,
            "search.html",
            {
                "q": q,
                "source_root": source_root,
                "file_type": file_type,
                "modified_after": modified_after,
                "modified_before": modified_before,
                "folders": folders,
                "file_types": sorted(SUPPORTED_TYPES),
                "results": results,
                "searched": bool(query),
                "error": error,
            },
        )

    @app.post("/open")
    async def open_file(request: Request, path: str = Form(...)):
        """Open a source file with the OS default handler (FR-9).

        Only paths registered as live documents may be opened — arbitrary
        request-supplied paths are rejected.
        """
        registered = {d["path"] for d in state.registry.list_documents()}
        if path not in registered:
            raise HTTPException(
                status_code=404, detail="Path is not a registered document; refusing to open it."
            )
        if sys.platform == "darwin":
            cmd = ["open", path]
        elif sys.platform.startswith("linux"):
            cmd = ["xdg-open", path]
        else:
            raise HTTPException(
                status_code=501,
                detail=f"Opening files is not supported on platform {sys.platform!r}.",
            )
        subprocess.Popen(cmd)
        referer = request.headers.get("referer") or "/"
        return RedirectResponse(referer, status_code=303)

    # ------------------------------------------------------------------ #
    # Chat (streaming, persisted)
    # ------------------------------------------------------------------ #

    @app.get("/chat")
    async def chat_page(request: Request):
        conversations = state.registry.list_conversations()
        return templates.TemplateResponse(
            request,
            "chat.html",
            {
                "conversations": conversations,
                "active": None,
                "messages": [],
            },
        )

    @app.get("/chat/{conversation_id}")
    async def chat_conversation(request: Request, conversation_id: str):
        conversation = state.registry.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        conversations = state.registry.list_conversations()
        messages = state.registry.list_messages(conversation_id)
        return templates.TemplateResponse(
            request,
            "chat.html",
            {
                "conversations": conversations,
                "active": conversation,
                "messages": messages,
            },
        )

    @app.post("/chat/send")
    async def chat_send(message: str = Form(...), conversation_id: str = Form("")):
        # Persist the user's message up front: a user message is never partial,
        # so it must exist before streaming begins (and even if the stream
        # never starts, the question itself is real).
        if not conversation_id:
            conversation_id = state.registry.create_conversation(title=message[:80])
        state.registry.add_message(conversation_id, role="user", content=message)
        # Build history from the conversation's prior messages, EXCLUDING the
        # user message just persisted (it is passed separately as `message`).
        # list_messages is oldest-first, so the last row is the one just added.
        prior_rows = state.registry.list_messages(conversation_id)
        history = [
            {"role": row["role"], "content": row["content"]} for row in prior_rows[:-1]
        ]

        registry = state.registry
        provider = state.chat_provider

        def event_stream():
            # On any error before the stream completes, emit one {"error": ...}
            # SSE event and do NOT persist an assistant message — the turn is
            # retryable from the client, and the user's question stays.
            rewritten_query = None
            final_event = None
            try:
                for event in answer_turn_stream(
                    provider,
                    state.settings,
                    registry,
                    state.vectors,
                    state.embedder,
                    history,
                    message,
                ):
                    if "rewritten_query" in event:
                        rewritten_query = event["rewritten_query"]
                    if event.get("final"):
                        final_event = event
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as exc:
                # ChatError, hybrid_search failures, embedding failures — all
                # become one SSE error event. GeneratorExit (a BaseException,
                # not Exception) is NOT caught here: a client disconnect
                # propagates and stops the generator cleanly without
                # persisting a partial assistant row.
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
                return
            # Persist the assistant message ONLY after the generator has
            # finished producing the final event. If the client disconnects
            # mid-stream, Starlette closes this generator at the last yield
            # (GeneratorExit) and control never reaches here, so a partial
            # assistant row is never written.
            if final_event is not None:
                registry.add_message(
                    conversation_id,
                    role="assistant",
                    content=final_event["content"],
                    rewritten_query=rewritten_query,
                    citations=final_event.get("citations"),
                    model=final_event.get("model"),
                    prompt_tokens=final_event.get("prompt_tokens"),
                    completion_tokens=final_event.get("completion_tokens"),
                )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/chat/{conversation_id}/delete")
    async def chat_delete(conversation_id: str):
        if state.registry.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        state.registry.delete_conversation(conversation_id)
        return RedirectResponse("/chat", status_code=303)

    # ------------------------------------------------------------------ #
    # Folders (FR-1)
    # ------------------------------------------------------------------ #

    @app.get("/folders")
    async def folders_page(request: Request):
        folders = state.registry.list_watched_folders()
        counts = state.registry.counts_by_root()
        for f in folders:
            f["doc_count"] = counts.get(f["path"], 0)
        return templates.TemplateResponse(request, "folders.html", {"folders": folders})

    @app.post("/folders/add")
    async def folders_add(path: str = Form(...), include: str = Form(""), exclude: str = Form("")):
        folder = Path(path).expanduser()
        if not folder.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a directory: {path}")
        state.registry.add_watched_folder(str(folder), include.strip(), exclude.strip())
        return RedirectResponse("/folders", status_code=303)

    @app.post("/folders/remove")
    async def folders_remove(folder_id: int = Form(...)):
        folders = state.registry.list_watched_folders()
        folder = next((f for f in folders if f["folder_id"] == folder_id), None)
        if folder is None:
            raise HTTPException(status_code=404, detail=f"Unknown folder id: {folder_id}")
        # Hold the indexer's single-writer lock so a running index job cannot
        # re-insert documents/chunks/vectors for this root while it is being
        # removed (raises JobAlreadyRunningError -> 409 while a job is active).
        with writer_lock():
            # Collect chunk ids before the registry drops the rows, then clear
            # vectors (FR-10: removing a watched folder removes its documents
            # from the index).
            chunk_ids: list[str] = []
            for doc in state.registry.list_documents():
                if doc["source_root"] == folder["path"]:
                    chunk_ids.extend(state.registry.get_chunk_ids(doc["doc_id"]))
            state.registry.remove_watched_folder(folder_id)
            if chunk_ids:
                state.vectors.delete(chunk_ids)
        return RedirectResponse("/folders", status_code=303)

    # ------------------------------------------------------------------ #
    # Index operations (FR-6 / FR-10)
    # ------------------------------------------------------------------ #

    @app.get("/index")
    async def index_page(request: Request):
        job = state.jobs.snapshot()
        plan_info: dict | None = None
        plan_error: str | None = None
        incompatible_reason: str | None = None
        if job["status"] != "running":  # avoid scanning underneath an active job
            try:
                indexer = state.indexer
                incompatible_reason = indexer.compatibility_error()
                plan = indexer.plan()
                plan_info = {
                    "new": len(plan.new),
                    "modified": len(plan.modified),
                    "deleted": len(plan.deleted),
                    "unchanged": len(plan.unchanged),
                    "estimated_tokens": plan.estimated_tokens,
                    "estimated_cost_usd": plan.estimated_cost_usd,
                }
            except Exception as exc:
                plan_error = str(exc)
        runs = state.registry.list_runs()
        failures = state.registry.list_documents(status="failed")
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "job": job,
                "plan": plan_info,
                "plan_error": plan_error,
                "incompatible_reason": incompatible_reason,
                "chunking_strategy": state.settings.chunking_strategy,
                "chunk_target_tokens": state.settings.chunk_target_tokens,
                "runs": runs,
                "failures": failures,
            },
        )

    @app.post("/index/settings")
    async def index_settings(
        chunking_strategy: str = Form(...),
        chunk_target_tokens: int = Form(...),
    ):
        if chunking_strategy not in STRATEGIES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown chunking strategy: {chunking_strategy!r}",
            )
        state.apply_chunking_settings(chunking_strategy, chunk_target_tokens)
        return RedirectResponse("/index", status_code=303)

    @app.post("/index/run")
    async def index_run(full_rebuild: str = Form("")):
        rebuild = full_rebuild.lower() in ("1", "true", "on", "yes")
        try:
            indexer = state.indexer  # surface config errors (e.g. missing API key) now
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.jobs.start(
            lambda on_progress: indexer.run(full_rebuild=rebuild, on_progress=on_progress),
            full_rebuild=rebuild,
        )
        return RedirectResponse("/index", status_code=303)

    @app.get("/index/status")
    async def index_status():
        return JSONResponse(state.jobs.snapshot())

    @app.post("/collection/delete")
    async def collection_delete():
        """Delete the collection (FR-10): drop every document, chunk, vector,
        run record, and the compatibility fingerprint. Watched-folder
        registrations are kept so the user can re-index later. Rejected with
        409 while an indexing job is running."""
        with writer_lock():
            state.vectors.reset()
            state.registry.delete_collection()
        return RedirectResponse("/index", status_code=303)

    return app
