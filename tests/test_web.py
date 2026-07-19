"""Tests for the web layer (rag_kit/web/app.py).

Uses FastAPI's TestClient with the fake embedding provider and a tmp data dir,
per the PRD's no-API-secrets test policy. Background index jobs run on real
threads inside the test process; tests poll /index/status to await completion.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

import rag_kit.web.app as webapp
from rag_kit.config import Settings
from rag_kit.llm import FakeChat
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


@pytest.fixture()
def chat(tmp_path: Path):
    """Web fixture with a FakeChat provider wired into the app (for chat tests)."""
    settings = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="fake",
        chunking_strategy="sentence",
        chunk_target_tokens=800,
        chunk_overlap_tokens=0,
    )
    app = create_app(settings, chat_provider=FakeChat(["the answer is forty-two."]))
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


def test_search_date_inputs_parse_and_persist(web, monkeypatch: pytest.MonkeyPatch) -> None:
    _, client, _ = web
    captured: dict = {}

    def fake_hybrid_search(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(webapp, "hybrid_search", fake_hybrid_search)

    resp = client.get(
        "/",
        params={
            "q": "apples",
            "modified_after": "2026-01-15",
            "modified_before": "2026-02-01",
        },
    )

    assert resp.status_code == 200
    assert 'name="modified_after" value="2026-01-15"' in resp.text
    assert 'name="modified_before" value="2026-02-01"' in resp.text
    assert captured["modified_after"] == datetime.strptime("2026-01-15", "%Y-%m-%d").timestamp()
    assert captured["modified_before"] == datetime.strptime("2026-02-01", "%Y-%m-%d").timestamp()


def test_search_date_invalid_shows_error_banner(web) -> None:
    _, client, _ = web

    resp = client.get("/", params={"q": "apples", "modified_after": "2026-99-99"})

    assert resp.status_code == 200
    assert "Search failed:" in resp.text
    assert "does not match format" in resp.text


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


def test_chunking_strategy_settings_persist_and_show_incompatibility(web) -> None:
    app, client, tmp_path = web
    docs = make_docs(tmp_path)
    add_folder(client, docs)
    app.state.ragkit.indexer.run()

    result: dict = {}

    def post_settings() -> None:
        result["resp"] = client.post(
            "/index/settings",
            data={"chunking_strategy": "token", "chunk_target_tokens": "512"},
            follow_redirects=False,
        )

    thread = threading.Thread(target=post_settings, daemon=True)
    thread.start()
    thread.join(timeout=1.0)
    assert not thread.is_alive(), "POST /index/settings deadlocked"

    resp = result["resp"]
    assert resp.status_code == 303
    ragkit = app.state.ragkit
    assert ragkit.registry.get_setting("chunking_strategy") == "token"
    assert ragkit.registry.get_setting("chunk_target_tokens") == "512"
    assert ragkit.settings.chunking_strategy == "token"
    assert ragkit.settings.chunk_target_tokens == 512

    resp = client.get("/index")
    assert resp.status_code == 200
    assert "The embedding/chunking configuration has changed" in resp.text
    assert "Full rebuild" in resp.text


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


# --------------------------------------------------------------------------- #
# chat (streaming, persisted) — uses FakeChat as the chat provider
# --------------------------------------------------------------------------- #


def _parse_sse(text: str) -> list[dict]:
    """Parse `data: {json}\n\n` SSE messages from a response body into dicts."""
    events: list[dict] = []
    for part in text.split("\n\n"):
        if not part.startswith("data: "):
            continue
        try:
            events.append(json.loads(part[len("data: ") :]))
        except ValueError:
            pass
    return events


def _index_docs(app, tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "apples.md").write_text(
        "# Apples\n\nA document about apples, orchards, and cider pressing."
    )
    app.state.ragkit.registry.add_watched_folder(str(docs), "", "")
    app.state.ragkit.indexer.run()
    return docs


def test_chat_page_empty_sidebar(chat) -> None:
    _, client, _ = chat
    resp = client.get("/chat")
    assert resp.status_code == 200
    assert "No conversations yet" in resp.text
    # composer is present
    assert 'name="message"' in resp.text
    assert 'name="conversation_id"' in resp.text


def test_chat_send_creates_conversation_and_streams_response(chat) -> None:
    app, client, tmp_path = chat
    _index_docs(app, tmp_path)

    resp = client.post(
        "/chat/send",
        data={"message": "what about apples?", "conversation_id": ""},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    assert len(events) >= 2  # rewritten_query + deltas + final
    # First event is the rewritten query (first turn: message verbatim).
    assert "rewritten_query" in events[0]
    assert events[0]["rewritten_query"] == "what about apples?"
    # Delta events present.
    deltas = [e for e in events if "delta" in e]
    assert deltas  # at least one delta
    # Exactly one final event with citations.
    finals = [e for e in events if e.get("final")]
    assert len(finals) == 1
    final = finals[0]
    assert final["content"] == "the answer is forty-two."
    assert final["model"] == "fake-chat"
    assert isinstance(final["citations"], list)

    # The conversation was persisted (user + assistant).
    convs = app.state.ragkit.registry.list_conversations()
    assert len(convs) == 1
    cid = convs[0]["conversation_id"]
    msgs = app.state.ragkit.registry.list_messages(cid)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "what about apples?"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "the answer is forty-two."
    assert msgs[1]["model"] == "fake-chat"
    # Citations round-tripped as a JSON list.
    assert isinstance(msgs[1]["citations"], list)


def test_chat_send_with_existing_conversation_id_reuses_history(chat) -> None:
    app, client, tmp_path = chat
    _index_docs(app, tmp_path)

    # First turn: create a conversation and get its id.
    resp = client.post(
        "/chat/send", data={"message": "what about apples?", "conversation_id": ""}
    )
    events = _parse_sse(resp.text)
    assert any(e.get("final") for e in events)

    cid = app.state.ragkit.registry.list_conversations()[0]["conversation_id"]

    # The conversation history is visible via GET /chat/{id}.
    resp = client.get(f"/chat/{cid}")
    assert resp.status_code == 200
    assert "what about apples?" in resp.text
    assert "the answer is forty-two" in resp.text

    # Second turn: reuse the same conversation_id. With non-empty history,
    # condense_query calls the LLM (pops one response), then stream_answer calls
    # the provider with stream=True (pops another). Extend the queue with both.
    app.state.ragkit._chat_provider._responses.extend(
        [
            "condensed: apples and cider?",  # condense output (non-streaming)
            "a second answer arrives.",  # streamed answer
        ]
    )

    resp = client.post(
        "/chat/send", data={"message": "and cider?", "conversation_id": cid}
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    finals = [e for e in events if e.get("final")]
    assert len(finals) == 1
    assert finals[0]["content"] == "a second answer arrives."

    # The same conversation now has 4 messages (user, assistant, user, assistant).
    msgs = app.state.ragkit.registry.list_messages(cid)
    assert len(msgs) == 4
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == "and cider?"
    assert msgs[3]["content"] == "a second answer arrives."

    # Only one conversation exists.
    assert len(app.state.ragkit.registry.list_conversations()) == 1


def test_chat_conversation_404_for_unknown_id(chat) -> None:
    _, client, _ = chat
    resp = client.get("/chat/does-not-exist", follow_redirects=False)
    assert resp.status_code == 404


def test_chat_delete_removes_conversation(chat) -> None:
    app, client, tmp_path = chat
    _index_docs(app, tmp_path)

    client.post("/chat/send", data={"message": "hello", "conversation_id": ""})
    convs = app.state.ragkit.registry.list_conversations()
    assert len(convs) == 1
    cid = convs[0]["conversation_id"]
    assert len(app.state.ragkit.registry.list_messages(cid)) == 2

    resp = client.post(f"/chat/{cid}/delete", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/chat"
    assert app.state.ragkit.registry.list_conversations() == []
    assert app.state.ragkit.registry.list_messages(cid) == []


def test_chat_delete_404_for_unknown_id(chat) -> None:
    _, client, _ = chat
    resp = client.post("/chat/does-not-exist/delete", follow_redirects=False)
    assert resp.status_code == 404


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", 0))
        except PermissionError as exc:
            pytest.skip(f"local socket bind is not permitted: {exc}")
        return s.getsockname()[1]


class _SlowFakeChat:
    """FakeChat-like provider that sleeps between deltas, so a real HTTP client
    can disconnect mid-stream before the final event is produced. This is the
    only way to exercise the "client disconnect -> no persistence" path: the
    in-process TestClient runs the generator to completion regardless of how
    early the test client stops reading."""

    def __init__(self, responses: list[str], delay: float = 0.3) -> None:
        self._responses = list(responses)
        self._delay = delay
        self._model = "fake-chat"

    def complete(self, messages, *, stream: bool = False):
        if not self._responses:
            from rag_kit.llm.base import ChatError

            raise ChatError("no scripted response left")
        content = self._responses.pop(0)
        for word in content.split():
            yield {"delta": word + " "}
            time.sleep(self._delay)
        yield {
            "final": True,
            "content": content,
            "prompt_tokens": 0,
            "completion_tokens": len(content.split()),
            "model": self._model,
        }


def test_chat_client_disconnect_does_not_persist_assistant(tmp_path: Path) -> None:
    """A client that disconnects mid-stream must not cause a partial assistant
    row to be written — only the user's message (persisted before streaming
    starts) should remain. This is the key correctness property of the chat
    persistence design, and requires a real uvicorn server (the in-process
    TestClient runs the server generator to completion regardless of how early
    the test client stops reading)."""
    port = _free_port()
    settings = Settings(
        data_dir=tmp_path / "data",
        embedding_provider="fake",
        chunking_strategy="sentence",
        chunk_target_tokens=800,
        chunk_overlap_tokens=0,
    )
    slow_chat_response = "alpha beta gamma delta epsilon zeta eta theta"
    slow_chat_delay = 0.3
    slow_chat = _SlowFakeChat([slow_chat_response], delay=slow_chat_delay)
    app = create_app(settings, chat_provider=slow_chat)
    _index_docs(app, tmp_path)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait for the server to accept connections.
        for _ in range(50):
            try:
                httpx.get(f"{base_url}/chat", timeout=1.0)
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("uvicorn did not start in time")

        # Start a streaming request, read one delta, then close the response.
        with httpx.Client() as http_client:
            with http_client.stream(
                "POST",
                f"{base_url}/chat/send",
                data={"message": "hello apples", "conversation_id": ""},
            ) as resp:
                saw_delta = False
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        try:
                            event = json.loads(line[len("data: ") :])
                        except ValueError:
                            continue
                        if "delta" in event:
                            saw_delta = True
                            break
                assert saw_delta, "never received a delta before closing"
            # Response is closed here — the server's generator should be
            # cancelled by Starlette on the next yield (the next delta).

        # Give the server a moment to process the disconnect and (crucially)
        # NOT persist anything. The wait must be longer than the full fake
        # stream so a run-to-completion-then-persist violation would be caught.
        total_stream_s = len(slow_chat_response.split()) * slow_chat_delay
        time.sleep(total_stream_s + 2.0)  # comfortably longer than the full stream

        conversations = app.state.ragkit.registry.list_conversations()
        assert len(conversations) == 1, "a conversation was created for the user's message"
        cid = conversations[0]["conversation_id"]
        msgs = app.state.ragkit.registry.list_messages(cid)
        # The user's message was persisted before streaming started.
        assert any(m["role"] == "user" for m in msgs)
        # The assistant message was NOT persisted — only the user's row exists.
        assert len(msgs) == 1, (
            f"expected only the user's message after disconnect, got {len(msgs)} "
            f"messages: {[(m['role'], m['content'][:30]) for m in msgs]}"
        )
        assert msgs[0]["role"] == "user"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
