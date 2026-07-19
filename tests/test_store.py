"""Tests for the SQLite registry and Chroma vector store."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry
from rag_kit.types import Chunk, ScannedFile


def make_file(path: str, root: str = "/root", file_hash: str = "h1") -> ScannedFile:
    return ScannedFile(
        path=Path(path),
        source_root=Path(root),
        file_type="md",
        size=100,
        modified_at=1000.0,
        file_hash=file_hash,
    )


def make_chunks(texts: list[str]) -> list[Chunk]:
    return [
        Chunk(text=t, chunk_index=i, heading=f"h{i}", token_count=len(t) // 4)
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def reg(tmp_path: Path) -> SqliteRegistry:
    return SqliteRegistry(tmp_path / "registry.db")


# --------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------- #


def test_schema_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "r.db"
    r1 = SqliteRegistry(db)
    r1.upsert_document(make_file("/root/a.md"), "ok", None, make_chunks(["alpha"]))
    r1.close()
    r2 = SqliteRegistry(db)  # re-init on the same file must not fail or drop data
    assert "/root/a.md" in r2.get_document_state()
    r2.close()


def test_wal_mode(reg: SqliteRegistry) -> None:
    mode = reg._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


# --------------------------------------------------------------------- #
# watched folders
# --------------------------------------------------------------------- #


def test_watched_folder_roundtrip(reg: SqliteRegistry) -> None:
    fid = reg.add_watched_folder("/root", "*.md", ".git/*")
    folders = reg.list_watched_folders()
    assert len(folders) == 1
    assert folders[0]["folder_id"] == fid
    assert folders[0]["path"] == "/root"
    assert folders[0]["include"] == "*.md"

    # re-adding the same path updates rules, keeps id
    fid2 = reg.add_watched_folder("/root", "*.txt", "")
    assert fid2 == fid
    assert reg.list_watched_folders()[0]["include"] == "*.txt"


def test_remove_watched_folder_removes_documents(reg: SqliteRegistry) -> None:
    fid = reg.add_watched_folder("/root", "", "")
    doc_id = reg.upsert_document(make_file("/root/a.md"), "ok", None, make_chunks(["alpha"]))
    reg.upsert_document(
        make_file("/other/b.md", root="/other"), "ok", None, make_chunks(["beta"])
    )
    removed = reg.remove_watched_folder(fid)
    assert removed == [doc_id]
    assert list(reg.get_document_state()) == ["/other/b.md"]
    assert reg.list_watched_folders() == []
    assert reg.keyword_search("alpha", 10) == []  # FTS rows are gone too
    assert reg.remove_watched_folder(999) == []


# --------------------------------------------------------------------- #
# upsert / re-upsert
# --------------------------------------------------------------------- #


def test_upsert_and_state(reg: SqliteRegistry) -> None:
    f = make_file("/root/a.md", file_hash="abc")
    doc_id = reg.upsert_document(f, "ok", None, make_chunks(["one", "two"]), title="Doc A")
    state = reg.get_document_state()
    assert state["/root/a.md"] == ("abc", 1000.0)
    docs = reg.list_documents()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == doc_id
    assert docs[0]["title"] == "Doc A"
    assert docs[0]["parse_status"] == "ok"


def test_reupsert_replaces_chunks_and_keeps_doc_id(reg: SqliteRegistry) -> None:
    f = make_file("/root/a.md")
    doc_id = reg.upsert_document(f, "ok", None, make_chunks(["oldtext one", "oldtext two"]))
    old_chunk_ids = reg.get_chunk_ids(doc_id)
    assert len(old_chunk_ids) == 2

    doc_id2 = reg.upsert_document(f, "ok", None, make_chunks(["newtext only"]))
    assert doc_id2 == doc_id
    new_chunk_ids = reg.get_chunk_ids(doc_id)
    assert len(new_chunk_ids) == 1
    assert set(new_chunk_ids).isdisjoint(old_chunk_ids)

    # FTS reflects only the new chunks
    assert reg.keyword_search("oldtext", 10) == []
    hits = reg.keyword_search("newtext", 10)
    assert [cid for cid, _ in hits] == new_chunk_ids


def test_upsert_failed_parse_records_error(reg: SqliteRegistry) -> None:
    reg.upsert_document(make_file("/root/bad.pdf"), "failed", "boom", [])
    failed = reg.list_documents(status="failed")
    assert len(failed) == 1
    assert failed[0]["parse_error"] == "boom"
    assert reg.list_documents(status="ok") == []


# --------------------------------------------------------------------- #
# tombstone / revival
# --------------------------------------------------------------------- #


def test_tombstone_and_revival(reg: SqliteRegistry) -> None:
    f = make_file("/root/a.md")
    doc_id = reg.upsert_document(f, "ok", None, make_chunks(["hello world"]))
    chunk_ids = reg.get_chunk_ids(doc_id)

    got_doc, got_chunks = reg.tombstone_document("/root/a.md")
    assert got_doc == doc_id
    assert got_chunks == chunk_ids
    assert reg.get_document_state() == {}  # tombstoned docs excluded
    assert reg.list_documents() == []
    assert reg.keyword_search("hello", 10) == []
    assert reg.counts_by_root() == {}

    # the path reappears: revived in place with the same doc_id
    revived_id = reg.upsert_document(f, "ok", None, make_chunks(["hello again"]))
    assert revived_id == doc_id
    assert "/root/a.md" in reg.get_document_state()
    assert len(reg.keyword_search("hello", 10)) == 1


def test_tombstone_unknown_path(reg: SqliteRegistry) -> None:
    assert reg.tombstone_document("/nope.md") == ("", [])


# --------------------------------------------------------------------- #
# keyword search
# --------------------------------------------------------------------- #


def test_keyword_search_finds_expected_chunk(reg: SqliteRegistry) -> None:
    doc_id = reg.upsert_document(
        make_file("/root/a.md"),
        "ok",
        None,
        make_chunks(
            [
                "the quarterly revenue grew by ten percent",
                "employees enjoyed the summer picnic",
            ]
        ),
    )
    chunk_ids = reg.get_chunk_ids(doc_id)
    hits = reg.keyword_search("quarterly revenue", 10)
    assert len(hits) == 1
    assert hits[0][0] == chunk_ids[0]
    assert hits[0][1] > 0  # negated bm25: higher = better


def test_keyword_search_ranks_better_match_first(reg: SqliteRegistry) -> None:
    doc_id = reg.upsert_document(
        make_file("/root/a.md"),
        "ok",
        None,
        make_chunks(
            [
                "apple apple apple orchard harvest",
                "one apple fell far from the tree among many other words here",
            ]
        ),
    )
    chunk_ids = reg.get_chunk_ids(doc_id)
    hits = reg.keyword_search("apple", 10)
    assert len(hits) == 2
    assert hits[0][0] == chunk_ids[0]
    assert hits[0][1] > hits[1][1]


@pytest.mark.parametrize(
    "hostile",
    [
        'a AND OR *',
        '"unbalanced quote',
        "(parens) AND NOT (more)",
        "col:value NEAR/3 thing",
        "-\"; DROP TABLE chunks; --",
        "* ^ { } [ ]",
        "",
        "   ",
        "AND OR NOT NEAR",
    ],
)
def test_keyword_search_survives_hostile_queries(reg: SqliteRegistry, hostile: str) -> None:
    reg.upsert_document(make_file("/root/a.md"), "ok", None, make_chunks(["safe text here"]))
    reg.keyword_search(hostile, 10)  # must not raise


def test_keyword_search_hostile_query_still_matches_terms(reg: SqliteRegistry) -> None:
    doc_id = reg.upsert_document(
        make_file("/root/a.md"), "ok", None, make_chunks(["find the needle here"])
    )
    hits = reg.keyword_search('needle AND OR * (")', 10)
    assert [cid for cid, _ in hits] == reg.get_chunk_ids(doc_id)


# --------------------------------------------------------------------- #
# helpers: get_chunks / counts_by_root / list_documents
# --------------------------------------------------------------------- #


def test_get_chunks_joins_document_fields(reg: SqliteRegistry) -> None:
    doc_id = reg.upsert_document(
        make_file("/root/a.md"), "ok", None, make_chunks(["alpha", "beta"]), title="Title A"
    )
    ids = reg.get_chunk_ids(doc_id)
    rows = reg.get_chunks([ids[1], ids[0], "missing-id"])
    assert [r["chunk_id"] for r in rows] == [ids[1], ids[0]]  # input order, unknowns skipped
    assert rows[0]["path"] == "/root/a.md"
    assert rows[0]["title"] == "Title A"
    assert rows[0]["source_root"] == "/root"
    assert rows[0]["file_type"] == "md"
    assert rows[0]["text"] == "beta"
    assert rows[0]["heading"] == "h1"
    assert reg.get_chunks([]) == []


def test_counts_by_root(reg: SqliteRegistry) -> None:
    reg.upsert_document(make_file("/r1/a.md", root="/r1"), "ok", None, [])
    reg.upsert_document(make_file("/r1/b.md", root="/r1"), "ok", None, [])
    reg.upsert_document(make_file("/r2/c.md", root="/r2"), "ok", None, [])
    assert reg.counts_by_root() == {"/r1": 2, "/r2": 1}
    reg.tombstone_document("/r2/c.md")
    assert reg.counts_by_root() == {"/r1": 2}


# --------------------------------------------------------------------- #
# collections fingerprint / runs
# --------------------------------------------------------------------- #


def test_collection_fingerprint(reg: SqliteRegistry) -> None:
    assert reg.get_collection_fingerprint() is None
    reg.set_collection_fingerprint("openai_compatible", "text-embedding-3-small", 1536, "sentence")
    fp = reg.get_collection_fingerprint()
    assert fp == {
        "provider": "openai_compatible",
        "model": "text-embedding-3-small",
        "dimension": 1536,
        "chunking": "sentence",
    }
    reg.set_collection_fingerprint("local", "minilm", 384, "token")  # single row: replaced
    assert reg.get_collection_fingerprint()["model"] == "minilm"


def test_settings_roundtrip(reg: SqliteRegistry) -> None:
    assert reg.get_setting("chunking_strategy") is None
    reg.set_setting("chunking_strategy", "sentence")
    assert reg.get_setting("chunking_strategy") == "sentence"
    reg.set_setting("chunking_strategy", "token")
    assert reg.get_setting("chunking_strategy") == "token"


def test_index_runs(reg: SqliteRegistry) -> None:
    run_id = reg.start_run(estimated_tokens=500)
    runs = reg.list_runs()
    assert runs[0]["run_id"] == run_id
    assert runs[0]["status"] == "running"
    assert runs[0]["estimated_tokens"] == 500

    reg.finish_run(run_id, "completed", {"new": 3, "failed": 1}, actual_tokens=480)
    runs = reg.list_runs()
    assert runs[0]["status"] == "completed"
    assert runs[0]["counts"] == {"new": 3, "failed": 1}
    assert runs[0]["actual_tokens"] == 480
    assert runs[0]["finished_at"] is not None


# --------------------------------------------------------------------- #
# chroma vector store
# --------------------------------------------------------------------- #


@pytest.fixture
def vs(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(tmp_path / "chroma")


def test_chroma_add_query_delete_roundtrip(vs: ChromaVectorStore) -> None:
    vs.add(
        ["c1", "c2", "c3"],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]],
        [{"file_type": "md"}, {"file_type": "pdf"}, {"file_type": "md"}],
    )
    hits = vs.query([1.0, 0.0, 0.0], top_k=3)
    assert [cid for cid, _ in hits] == ["c1", "c3", "c2"]
    # cosine similarity: identical vector ~1.0, orthogonal ~0.0; best-first
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[2][1] == pytest.approx(0.0, abs=1e-5)
    assert hits[0][1] > hits[1][1] > hits[2][1]

    vs.delete(["c1"])
    hits = vs.query([1.0, 0.0, 0.0], top_k=3)
    assert "c1" not in [cid for cid, _ in hits]
    assert vs.count() == 2


def test_chroma_query_empty_collection(vs: ChromaVectorStore) -> None:
    assert vs.query([1.0, 0.0, 0.0], top_k=5) == []


def test_chroma_top_k_larger_than_count(vs: ChromaVectorStore) -> None:
    vs.add(["c1"], [[1.0, 0.0, 0.0]], [{"file_type": "md"}])
    hits = vs.query([1.0, 0.0, 0.0], top_k=10)
    assert len(hits) == 1


def test_chroma_where_filter(vs: ChromaVectorStore) -> None:
    vs.add(
        ["c1", "c2", "c3"],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [
            {"file_type": "md", "source_root": "/r1"},
            {"file_type": "pdf", "source_root": "/r1"},
            {"file_type": "md", "source_root": "/r2"},
        ],
    )
    hits = vs.query([1.0, 0.0, 0.0], top_k=10, where={"file_type": "md"})
    assert sorted(cid for cid, _ in hits) == ["c1", "c3"]

    # multi-key filter is normalized to $and
    hits = vs.query([1.0, 0.0, 0.0], top_k=10, where={"file_type": "md", "source_root": "/r1"})
    assert [cid for cid, _ in hits] == ["c1"]


def test_chroma_persistence(tmp_path: Path) -> None:
    d = tmp_path / "chroma"
    vs1 = ChromaVectorStore(d)
    vs1.add(["c1"], [[0.5, 0.5, 0.0]], [{"file_type": "md"}])
    vs2 = ChromaVectorStore(d)  # reopen from disk
    assert vs2.count() == 1
    assert vs2.query([0.5, 0.5, 0.0], top_k=1)[0][0] == "c1"


def test_chroma_add_empty_noop(vs: ChromaVectorStore) -> None:
    vs.add([], [], [])
    vs.delete([])
    assert vs.count() == 0


# --------------------------------------------------------------------- #
# delete collection (FR-10)
# --------------------------------------------------------------------- #


def test_delete_collection_wipes_index_state(reg: SqliteRegistry) -> None:
    reg.add_watched_folder("/root", "", "")
    reg.upsert_document(make_file("/root/a.md"), "ok", None, make_chunks(["alpha text"]))
    reg.set_collection_fingerprint("fake", "fake-bow-32", 32, "sentence:800:0")
    run_id = reg.start_run(10)
    reg.finish_run(run_id, "completed", {"new": 1}, 10)

    reg.delete_collection()

    assert reg.list_documents() == []
    assert reg.get_document_state() == {}
    assert reg.keyword_search("alpha", 10) == []
    assert reg.get_collection_fingerprint() is None
    assert reg.list_runs() == []
    assert len(reg.list_watched_folders()) == 1  # folder registrations survive


# --------------------------------------------------------------------- #
# cross-thread transaction isolation
# --------------------------------------------------------------------- #


def test_concurrent_writes_from_two_threads_stay_consistent(reg: SqliteRegistry) -> None:
    """Writes from a background thread must not interleave with (or commit /
    roll back) the other thread's in-flight transaction on the shared
    connection."""
    import threading

    errors: list[BaseException] = []
    n = 50

    def upserts() -> None:
        try:
            for i in range(n):
                reg.upsert_document(
                    make_file(f"/root/t{i}.md"), "ok", None, make_chunks(["one two", "three"])
                )
        except BaseException as exc:  # pragma: no cover - surfaced via assert below
            errors.append(exc)

    def folders() -> None:
        try:
            for i in range(n):
                reg.add_watched_folder(f"/other{i}", "", "")
                reg.tombstone_document(f"/root/t{i}.md")  # may or may not exist yet
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=upserts), threading.Thread(target=folders)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors
    assert all(not t.is_alive() for t in threads)
    # every surviving (non-tombstoned) document has exactly its two chunks,
    # each mirrored in FTS — no half-committed upserts
    for doc in reg.list_documents():
        chunk_ids = reg.get_chunk_ids(doc["doc_id"])
        assert len(chunk_ids) == 2
        assert len(reg.get_chunks(chunk_ids)) == 2
    hits = reg.keyword_search("three", n * 2)
    assert len(hits) == len(reg.list_documents())


# --------------------------------------------------------------------- #
# conversations & messages (chat persistence)
# --------------------------------------------------------------------- #


def test_conversation_create_and_get(reg: SqliteRegistry) -> None:
    cid = reg.create_conversation(title="first turn")
    got = reg.get_conversation(cid)
    assert got is not None
    assert got["conversation_id"] == cid
    assert got["title"] == "first turn"
    assert got["created_at"] == got["updated_at"]
    # Unknown id returns None.
    assert reg.get_conversation("does-not-exist") is None


def test_conversation_list_orders_by_updated_at_desc(reg: SqliteRegistry) -> None:
    c1 = reg.create_conversation(title="older")
    c2 = reg.create_conversation(title="newer")
    # Add a message to c1 so its updated_at advances past c2's.
    reg.add_message(c1, role="user", content="hello")
    convs = reg.list_conversations()
    # c1 was touched more recently (bumped by add_message) -> first.
    assert convs[0]["conversation_id"] == c1
    assert convs[1]["conversation_id"] == c2
    # Add a message to c2 so it becomes the most recent.
    reg.add_message(c2, role="user", content="hi again")
    convs = reg.list_conversations()
    assert convs[0]["conversation_id"] == c2
    assert convs[1]["conversation_id"] == c1


def test_conversation_add_message_bumps_updated_at(reg: SqliteRegistry) -> None:
    cid = reg.create_conversation(title="bump test")
    before = reg.get_conversation(cid)["updated_at"]
    # Ensure time advances (created_at == updated_at at creation).
    import time as _time

    _time.sleep(0.01)
    reg.add_message(cid, role="user", content="hello")
    after = reg.get_conversation(cid)["updated_at"]
    assert after > before


def test_conversation_list_messages_ordering_and_citations_roundtrip(reg: SqliteRegistry) -> None:
    cid = reg.create_conversation(title="roundtrip")
    m1 = reg.add_message(cid, role="user", content="question")
    reg.add_message(
        cid,
        role="assistant",
        content="answer",
        rewritten_query="rewritten",
        citations=[
            {"rank": 1, "chunk_id": "c1", "path": "/a.md", "heading": "A"},
            {"rank": 2, "chunk_id": "c2", "path": "/b.md", "heading": None},
        ],
        model="fake-chat",
        prompt_tokens=5,
        completion_tokens=2,
    )
    msgs = reg.list_messages(cid)
    assert [m["message_id"] for m in msgs] == [m1, msgs[1]["message_id"]]
    # Ordering: oldest first (by created_at ASC).
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "question"
    assert msgs[0]["rewritten_query"] is None
    assert msgs[0]["citations"] is None  # user message has no citations
    assert msgs[0]["model"] is None

    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "answer"
    assert msgs[1]["rewritten_query"] == "rewritten"
    assert msgs[1]["model"] == "fake-chat"
    assert msgs[1]["prompt_tokens"] == 5
    assert msgs[1]["completion_tokens"] == 2
    # citations JSON round-trips through a Python list, preserving types.
    citations = msgs[1]["citations"]
    assert isinstance(citations, list)
    assert len(citations) == 2
    assert citations[0] == {
        "rank": 1,
        "chunk_id": "c1",
        "path": "/a.md",
        "heading": "A",
    }
    assert citations[1]["heading"] is None


def test_conversation_delete_cascades_to_messages(reg: SqliteRegistry) -> None:
    cid = reg.create_conversation(title="to delete")
    reg.add_message(cid, role="user", content="one")
    reg.add_message(cid, role="assistant", content="two")
    assert len(reg.list_messages(cid)) == 2
    reg.delete_conversation(cid)
    assert reg.get_conversation(cid) is None
    # The messages are gone too (ON DELETE CASCADE).
    assert reg.list_messages(cid) == []


def test_conversation_delete_unknown_is_a_noop(reg: SqliteRegistry) -> None:
    # No exception, no row to delete.
    reg.delete_conversation("never-existed")
    assert reg.list_conversations() == []
