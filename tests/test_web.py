"""Tests for the web layer (rag_kit/web/app.py).

Uses FastAPI's TestClient with the fake embedding provider and a tmp data dir,
per the PRD's no-API-secrets test policy. Background index jobs run on real
threads inside the test process; tests poll /index/status to await completion.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import rag_kit.web.app as webapp
from rag_kit.config import Settings
from rag_kit.web.app import create_app


@pytest.fixture()
def web(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="fake",
        chunking_strategy="sentence",
        chunk_target_tokens=800,
        chunk_overlap_tokens=0,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield app, client, tmp_path


def make_docs(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "apples.md").write_text(
        "# Apples\n\nA document about apples, orchards, and cider pressing."
    )
    (docs / "bees.txt").write_text("Bees and honey. Beekeeping is about hives and nectar.")
    return docs


def add_folder(client: TestClient, docs: Path) -> None:
    resp = client.post("/folders/add", data={"path": str(docs)}, follow_redirects=False)
    assert resp.status_code == 303


def wait_for_job(client: TestClient, timeout: float = 60.0) -> dict:
    """Poll /index/status until the background job leaves the running state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get("/index/status").json()
        if status["status"] not in ("running", "idle"):
            return status
        time.sleep(0.05)
    raise AssertionError("index job did not finish within the timeout")


# --------------------------------------------------------------------------- #
# search end-to-end
# --------------------------------------------------------------------------- #


def test_search_renders_results_end_to_end(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)

    # Programmatic indexing through the app's own wired services.
    counts = app.state.ragkit.indexer.run()
    assert counts["new"] == 2

    resp = client.get("/", params={"q": "apples orchards cider"})
    assert resp.status_code == 200
    assert str(docs / "apples.md") in resp.text
    assert "badge" in resp.text  # matched-by badges rendered
    assert "keyword" in resp.text or "vector" in resp.text
    assert "score" in resp.text
    assert "Open file" in resp.text
    # persistent privacy footer
    assert "stay on this machine" in resp.text

    # file-type filter: restricting to txt drops the markdown hit
    resp = client.get("/", params={"q": "apples orchards cider", "file_type": "txt"})
    assert resp.status_code == 200
    assert str(docs / "apples.md") not in resp.text

    # empty query renders the page without results
    resp = client.get("/")
    assert resp.status_code == 200


# --------------------------------------------------------------------------- #
# folders
# --------------------------------------------------------------------------- #


def test_folders_add_and_remove(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)

    add_folder(client, docs)
    resp = client.get("/folders")
    assert resp.status_code == 200
    assert str(docs) in resp.text

    # index so the folder gains a doc count and vectors exist
    app.state.ragkit.indexer.run()
    resp = client.get("/folders")
    assert ">2<" in resp.text  # per-root document count
    assert app.state.ragkit.vectors.count() > 0

    folder_id = app.state.ragkit.registry.list_watched_folders()[0]["folder_id"]
    resp = client.post(
        "/folders/remove", data={"folder_id": str(folder_id)}, follow_redirects=False
    )
    assert resp.status_code == 303

    resp = client.get("/folders")
    assert str(docs) not in resp.text
    assert app.state.ragkit.registry.list_watched_folders() == []
    assert app.state.ragkit.registry.list_documents() == []
    assert app.state.ragkit.vectors.count() == 0  # vectors removed with the folder


def test_folders_add_rejects_non_directory(web) -> None:
    _, client, tmp_path = web
    resp = client.post(
        "/folders/add", data={"path": str(tmp_path / "missing")}, follow_redirects=False
    )
    assert resp.status_code == 400


def test_folders_remove_unknown_id(web) -> None:
    _, client, _ = web
    resp = client.post("/folders/remove", data={"folder_id": "999"}, follow_redirects=False)
    assert resp.status_code == 404


# --------------------------------------------------------------------------- #
# index operations
# --------------------------------------------------------------------------- #


def test_index_run_endpoint_completes_and_history_shows_counts(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)

    # plan preview shows estimates before any run (FR-6)
    resp = client.get("/index")
    assert resp.status_code == 200
    assert "Estimated tokens" in resp.text
    assert "Confirm and run" in resp.text

    resp = client.post("/index/run", follow_redirects=False)
    assert resp.status_code == 303

    status = wait_for_job(client)
    assert status["status"] == "completed"
    assert status["counts"]["new"] == 2
    assert status["counts"]["failed"] == 0

    # run history table reflects the completed run
    resp = client.get("/index")
    assert resp.status_code == 200
    assert "completed" in resp.text
    runs = app.state.ragkit.registry.list_runs()
    assert runs[0]["status"] == "completed"
    assert runs[0]["counts"]["new"] == 2

    # a second run skips everything (incremental)
    resp = client.post("/index/run", follow_redirects=False)
    assert resp.status_code == 303
    status = wait_for_job(client)
    assert status["status"] == "completed"
    assert status["counts"]["skipped"] == 2
    assert status["counts"]["new"] == 0


def test_index_run_conflict_returns_409(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)

    indexer = app.state.ragkit.indexer
    real_run = indexer.run
    started = threading.Event()
    release = threading.Event()

    def slow_run(**kwargs):
        started.set()
        assert release.wait(timeout=30), "test never released the gated run"
        return real_run(**kwargs)

    indexer.run = slow_run  # instance attribute shadows the bound method
    try:
        resp = client.post("/index/run", follow_redirects=False)
        assert resp.status_code == 303
        assert started.wait(timeout=10), "background job never started"

        conflict = client.post("/index/run", follow_redirects=False)
        assert conflict.status_code == 409
        assert "already running" in conflict.json()["error"]

        # the status endpoint reports the active job while it runs
        assert client.get("/index/status").json()["status"] == "running"
    finally:
        release.set()

    status = wait_for_job(client)
    assert status["status"] == "completed"


def test_index_failure_surfaces_in_status(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)

    def boom(**kwargs):
        raise RuntimeError("synthetic failure")

    app.state.ragkit.indexer.run = boom
    resp = client.post("/index/run", follow_redirects=False)
    assert resp.status_code == 303

    status = wait_for_job(client)
    assert status["status"] == "failed"
    assert "synthetic failure" in status["error"]

    resp = client.get("/index")
    assert "synthetic failure" in resp.text


# --------------------------------------------------------------------------- #
# open-file action
# --------------------------------------------------------------------------- #


class FakeSubprocess:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def Popen(self, cmd, *args, **kwargs):  # noqa: N802 - mirrors subprocess API
        self.calls.append(list(cmd))
        return None


def test_open_file_rejects_unregistered_paths(web, monkeypatch: pytest.MonkeyPatch) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)
    app.state.ragkit.indexer.run()

    fake = FakeSubprocess()
    monkeypatch.setattr(webapp, "subprocess", fake)

    # unregistered path (exists on disk but was never indexed) -> rejected
    secret = tmp_path / "secret.txt"
    secret.write_text("do not open")
    resp = client.post("/open", data={"path": str(secret)}, follow_redirects=False)
    assert resp.status_code == 404
    assert fake.calls == []

    # arbitrary system path -> rejected
    resp = client.post("/open", data={"path": "/etc/passwd"}, follow_redirects=False)
    assert resp.status_code == 404
    assert fake.calls == []

    # registered document path -> opened with the platform command
    registered = str(docs / "apples.md")
    resp = client.post("/open", data={"path": registered}, follow_redirects=False)
    assert resp.status_code == 303
    assert len(fake.calls) == 1
    assert fake.calls[0][-1] == registered
    assert fake.calls[0][0] in ("open", "xdg-open")


# --------------------------------------------------------------------------- #
# mutating operations are excluded from running jobs (FR-10)
# --------------------------------------------------------------------------- #


def test_folders_remove_rejected_while_job_holds_writer_lock(web) -> None:
    from rag_kit.indexer import writer_lock

    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)
    app.state.ragkit.indexer.run()

    folder_id = app.state.ragkit.registry.list_watched_folders()[0]["folder_id"]
    with writer_lock():  # simulate an active indexing job
        resp = client.post(
            "/folders/remove", data={"folder_id": str(folder_id)}, follow_redirects=False
        )
        assert resp.status_code == 409
        assert "already running" in resp.json()["error"]

    # nothing was removed while the job was active
    assert app.state.ragkit.registry.list_watched_folders() != []
    assert app.state.ragkit.vectors.count() > 0

    # once the lock is free the removal succeeds
    resp = client.post(
        "/folders/remove", data={"folder_id": str(folder_id)}, follow_redirects=False
    )
    assert resp.status_code == 303
    assert app.state.ragkit.vectors.count() == 0


# --------------------------------------------------------------------------- #
# delete collection (FR-10)
# --------------------------------------------------------------------------- #


def test_delete_collection_endpoint(web) -> None:
    from rag_kit.indexer import writer_lock

    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)
    app.state.ragkit.indexer.run()
    assert app.state.ragkit.vectors.count() > 0

    # rejected while a job holds the writer lock
    with writer_lock():
        resp = client.post("/collection/delete", follow_redirects=False)
        assert resp.status_code == 409

    resp = client.post("/collection/delete", follow_redirects=False)
    assert resp.status_code == 303
    ragkit = app.state.ragkit
    assert ragkit.vectors.count() == 0
    assert ragkit.registry.list_documents() == []
    assert ragkit.registry.list_runs() == []
    assert ragkit.registry.get_collection_fingerprint() is None
    assert ragkit.registry.list_watched_folders() != []  # folders survive

    # the UI exposes the operation
    resp = client.get("/index")
    assert "Delete collection" in resp.text

    # and the collection can be re-indexed afterwards
    counts = ragkit.indexer.run()
    assert counts["new"] == 2
