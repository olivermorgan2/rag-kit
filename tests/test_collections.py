"""CollectionStore: registry persistence, validation, data-dir placement, deletion."""

from __future__ import annotations

import json

import pytest

from rag_kit.collections import CollectionError, CollectionStore


@pytest.fixture()
def store(tmp_path):
    return CollectionStore(home=tmp_path / "home")


@pytest.fixture()
def corpus(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Alpha\n\nHello world.\n")
    return folder


def _folders(corpus):
    return [{"path": str(corpus), "include": "", "exclude": ""}]


def test_create_global_places_data_under_home(store, corpus):
    record = store.create(
        name="notes", folders=_folders(corpus), scope="global",
        embedding_provider="fake", embedding_model="fake",
        embedding_price_per_mtok=0.0,
    )
    assert record["data_dir"] == str(store.home / "collections" / "notes")
    assert (store.home / "collections" / "notes").is_dir()
    assert json.loads(store.registry_path.read_text())["notes"]["scope"] == "global"


def test_create_local_places_data_inside_folder(store, corpus):
    record = store.create(
        name="notes", folders=_folders(corpus), scope="local",
        embedding_provider="fake", embedding_model="fake",
        embedding_price_per_mtok=0.0,
    )
    assert record["data_dir"] == str(corpus / ".rag-kit" / "notes")
    assert (corpus / ".rag-kit" / "notes").is_dir()


def test_create_local_requires_exactly_one_folder(store, corpus, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    two = _folders(corpus) + [{"path": str(other), "include": "", "exclude": ""}]
    with pytest.raises(CollectionError, match="exactly one folder"):
        store.create(name="notes", folders=two, scope="local",
                     embedding_provider="fake", embedding_model="fake",
                     embedding_price_per_mtok=0.0)


@pytest.mark.parametrize("bad", ["", "Notes", "my notes", "-x", "a_b"])
def test_create_rejects_bad_names(store, corpus, bad):
    with pytest.raises(CollectionError, match="Collection names"):
        store.create(name=bad, folders=_folders(corpus), scope="global",
                     embedding_provider="fake", embedding_model="fake",
                     embedding_price_per_mtok=0.0)


def test_create_rejects_duplicate_name(store, corpus):
    kw = dict(folders=_folders(corpus), scope="global", embedding_provider="fake",
              embedding_model="fake", embedding_price_per_mtok=0.0)
    store.create(name="notes", **kw)
    with pytest.raises(CollectionError, match="already exists"):
        store.create(name="notes", **kw)


def test_create_rejects_bad_scope_and_chunking_and_missing_folder(store, corpus, tmp_path):
    kw = dict(folders=_folders(corpus), embedding_provider="fake",
              embedding_model="fake", embedding_price_per_mtok=0.0)
    with pytest.raises(CollectionError, match="scope"):
        store.create(name="a", scope="everywhere", **kw)
    with pytest.raises(CollectionError, match="chunking"):
        store.create(name="a", scope="global", chunking_strategy="magic", **kw)
    with pytest.raises(CollectionError, match="Not a directory"):
        store.create(name="a", scope="global",
                     folders=[{"path": str(tmp_path / "nope"), "include": "", "exclude": ""}],
                     embedding_provider="fake", embedding_model="fake",
                     embedding_price_per_mtok=0.0)


def test_create_rejects_folder_entry_without_path(store):
    with pytest.raises(CollectionError, match="path"):
        store.create(name="a", folders=[{"include": "", "exclude": ""}], scope="global",
                     embedding_provider="fake", embedding_model="fake",
                     embedding_price_per_mtok=0.0)


def test_create_rejects_empty_folder_path(store):
    with pytest.raises(CollectionError, match="path"):
        store.create(name="a", folders=[{"path": "", "include": "", "exclude": ""}],
                     scope="global", embedding_provider="fake", embedding_model="fake",
                     embedding_price_per_mtok=0.0)


def test_get_unknown_lists_known_names(store, corpus):
    store.create(name="notes", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    with pytest.raises(CollectionError, match="notes"):
        store.get("nope")


def test_delete_removes_entry_and_data_but_not_sources(store, corpus):
    store.create(name="notes", folders=_folders(corpus), scope="local",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    removed = store.delete("notes")
    assert not (corpus / ".rag-kit" / "notes").exists()
    assert (corpus / "a.md").exists()  # sources untouched
    assert removed["name"] == "notes"
    records, _ = store.list()
    assert records == []


def test_settings_for_builds_collection_settings(store, corpus, monkeypatch):
    # An env var must NOT leak into a collection's settings.
    monkeypatch.setenv("RAGKIT_CHUNKING_STRATEGY", "token")
    store.create(name="notes", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0, chunking_strategy="structure",
                 chunk_target_tokens=400)
    s = store.settings_for("notes")
    assert str(s.data_dir) == str(store.home / "collections" / "notes")
    assert s.embedding_provider == "fake"
    assert s.chunking_strategy == "structure"
    assert s.chunk_target_tokens == 400


def test_list_prunes_vanished_data_dirs(store, corpus):
    import shutil

    store.create(name="keep", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    store.create(name="gone", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    shutil.rmtree(store.home / "collections" / "gone")
    records, pruned = store.list()
    assert [r["name"] for r in records] == ["keep"]
    assert pruned == ["gone"]
    records, pruned = store.list()  # pruning persisted
    assert pruned == []


def test_read_corrupt_registry_raises_collection_error(store, corpus):
    store.create(name="notes", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    store.registry_path.write_text("{not json")
    with pytest.raises(CollectionError, match="corrupt"):
        store.get("notes")


def test_write_is_atomic_no_temp_left_behind(store, corpus):
    store.create(name="notes", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    leftovers = [p for p in store.home.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []
    records, _ = store.list()
    assert [r["name"] for r in records] == ["notes"]


def test_delete_refuses_suspicious_data_dir(store, corpus, tmp_path):
    store.create(name="notes", folders=_folders(corpus), scope="global",
                 embedding_provider="fake", embedding_model="fake",
                 embedding_price_per_mtok=0.0)
    decoy = tmp_path / "precious"
    decoy.mkdir()
    (decoy / "keep.txt").write_text("do not delete")
    records = store._read()
    records["notes"]["data_dir"] = str(decoy)
    store._write(records)
    with pytest.raises(CollectionError, match="Refusing to delete"):
        store.delete("notes")
    assert (decoy / "keep.txt").exists()
