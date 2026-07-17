# rag-kit Claude Plugin Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Claude Code plugin (skill + MCP server) that lets users create, index, and search named rag-kit collections — global or per-folder, each with its own embedding model and chunking — with no manual cloning.

**Architecture:** Library mode — a new `rag_kit/collections.py` maps collection names to private `data_dir`s + `Settings`; a new `rag_kit/mcp_server.py` (official `mcp` SDK, stdio) wires the existing pipeline (scanner → indexer → hybrid_search) behind six tools. A `claude-plugin/` directory plus a root `.claude-plugin/marketplace.json` make the repo installable via `/plugin marketplace add olivermorgan2/rag-kit`.

**Tech Stack:** Python 3.11+, `mcp>=1.2` (FastMCP, optional extra), existing rag-kit internals (pydantic-settings, SQLite+FTS5, Chroma), pytest with the built-in `fake` embedding provider.

**Spec:** `docs/superpowers/specs/2026-07-16-rag-kit-claude-plugin-design.md`

## Global Constraints

- Python `>=3.11`; ruff `line-length = 100`, `target-version = "py311"`. Run `uv run ruff check .` before every commit.
- `mcp` is an **optional** dependency (`[project.optional-dependencies] mcp`) AND a dev-group dep (so `uv sync` installs it for tests). Core install must not require it.
- Collection names: `^[a-z0-9][a-z0-9-]*$`, unique.
- Scopes: `global` (data under `<home>/collections/<name>`) or `local` (data under `<first-folder>/.rag-kit/<name>`; local scope requires **exactly one** folder).
- `<home>` = `$RAGKIT_HOME` if set, else `~/.rag-kit`. Registry file: `<home>/collections.json`.
- `delete_collection` removes the index data dir + registry entry only — **never source files**.
- `create_collection` embeds nothing; it returns a plan + cost estimate. Embedding happens only in `index_collection`.
- All tool functions raise `CollectionError` (a `ValueError`) for user-correctable problems; messages must say what to do next.
- Work on the existing `claude-plugin` branch. Commit after every task.

## File Structure

- Create: `rag_kit/collections.py` — collection registry + Settings construction (no MCP imports)
- Create: `rag_kit/mcp_server.py` — tool functions, curated model table, FastMCP wiring, `main()`
- Create: `tests/test_collections.py`, `tests/test_mcp_server.py`
- Modify: `pyproject.toml` — `mcp` extra, dev dep, `rag-kit-mcp` console script
- Create: `.claude-plugin/marketplace.json` (repo root)
- Create: `claude-plugin/.claude-plugin/plugin.json`, `claude-plugin/.mcp.json`, `claude-plugin/skills/rag-kit/SKILL.md`
- Modify: `README.md` — "Use from Claude (plugin)" section

---

### Task 1: Collection store — create / get / list / delete

**Files:**
- Create: `rag_kit/collections.py`
- Test: `tests/test_collections.py`

**Interfaces:**
- Consumes: `rag_kit.config.Settings` (pydantic-settings; explicit init kwargs outrank env vars).
- Produces (used by Tasks 2–6):
  - `CollectionError(ValueError)`
  - `CollectionStore(home: Path)` with:
    - `.create(name: str, folders: list[dict], scope: str, embedding_provider: str, embedding_model: str, embedding_price_per_mtok: float, chunking_strategy: str = "sentence", chunk_target_tokens: int = 800, chunk_overlap_tokens: int = 0) -> dict` — `folders` items are `{"path": str, "include": str, "exclude": str}`; returns the stored record; creates `data_dir` on disk.
    - `.get(name: str) -> dict` — raises `CollectionError` for unknown names, listing known ones.
    - `.list() -> tuple[list[dict], list[str]]` — `(records sorted by name, pruned_names)`.
    - `.delete(name: str) -> dict` — removes registry entry + `data_dir` tree, returns the removed record.
  - Record keys: `name, scope, data_dir (str), folders, embedding_provider, embedding_model, embedding_price_per_mtok, chunking_strategy, chunk_target_tokens, chunk_overlap_tokens, created_at (float)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_collections.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_collections.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag_kit.collections'`

- [ ] **Step 3: Write the implementation**

```python
# rag_kit/collections.py
"""Named collections: registry file, per-collection data dirs, Settings construction.

A collection pins (folders, embedding model, chunking strategy) to a private
rag_kit data_dir, so several collections — different models, different
chunking — coexist without touching each other. The registry lives at
``<home>/collections.json``; ``home`` is ``~/.rag-kit`` unless the caller
passes something else (the MCP server honors ``$RAGKIT_HOME``).
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from rag_kit.chunkers import STRATEGIES
from rag_kit.config import Settings

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")

VALID_SCOPES = ("global", "local")


class CollectionError(ValueError):
    """A user-correctable collection problem; the message says what to do."""


class CollectionStore:
    """CRUD over the collections registry plus per-collection Settings."""

    def __init__(self, home: Path) -> None:
        self.home = home.expanduser()
        self.registry_path = self.home / "collections.json"

    # ------------------------------------------------------------------ #
    # persistence
    # ------------------------------------------------------------------ #

    def _read(self) -> dict:
        if not self.registry_path.exists():
            return {}
        return json.loads(self.registry_path.read_text())

    def _write(self, records: dict) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #

    def create(
        self,
        name: str,
        folders: list[dict],
        scope: str,
        embedding_provider: str,
        embedding_model: str,
        embedding_price_per_mtok: float,
        chunking_strategy: str = "sentence",
        chunk_target_tokens: int = 800,
        chunk_overlap_tokens: int = 0,
    ) -> dict:
        if not _NAME_RE.match(name or ""):
            raise CollectionError(
                f"Invalid name {name!r}. Collection names must match [a-z0-9][a-z0-9-]*."
            )
        if scope not in VALID_SCOPES:
            raise CollectionError(f"Invalid scope {scope!r}; expected one of {VALID_SCOPES}.")
        if chunking_strategy not in STRATEGIES:
            raise CollectionError(
                f"Invalid chunking strategy {chunking_strategy!r}; expected one of {STRATEGIES}."
            )
        if not folders:
            raise CollectionError("At least one folder is required.")
        if scope == "local" and len(folders) != 1:
            raise CollectionError(
                "Local-scope collections take exactly one folder (the index lives inside it). "
                "Use scope='global' to watch several folders."
            )
        for f in folders:
            if not Path(f["path"]).is_dir():
                raise CollectionError(f"Not a directory: {f['path']}")
        records = self._read()
        if name in records:
            raise CollectionError(
                f"Collection {name!r} already exists. Pick another name or delete it first."
            )
        if scope == "global":
            data_dir = self.home / "collections" / name
        else:
            data_dir = Path(folders[0]["path"]) / ".rag-kit" / name
        record = {
            "name": name,
            "scope": scope,
            "data_dir": str(data_dir),
            "folders": folders,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_price_per_mtok": embedding_price_per_mtok,
            "chunking_strategy": chunking_strategy,
            "chunk_target_tokens": chunk_target_tokens,
            "chunk_overlap_tokens": chunk_overlap_tokens,
            "created_at": time.time(),
        }
        data_dir.mkdir(parents=True, exist_ok=True)
        records[name] = record
        self._write(records)
        return record

    def get(self, name: str) -> dict:
        records = self._read()
        if name not in records:
            known = ", ".join(sorted(records)) or "none"
            raise CollectionError(f"Unknown collection {name!r}. Known collections: {known}.")
        return records[name]

    def list(self) -> tuple[list[dict], list[str]]:
        """Return (records sorted by name, names pruned because their data_dir vanished)."""
        records = self._read()
        pruned = sorted(n for n, r in records.items() if not Path(r["data_dir"]).is_dir())
        if pruned:
            for name in pruned:
                del records[name]
            self._write(records)
        return sorted(records.values(), key=lambda r: r["name"]), pruned

    def delete(self, name: str) -> dict:
        """Remove the registry entry and index data. Source files are never touched."""
        record = self.get(name)
        records = self._read()
        del records[name]
        self._write(records)
        shutil.rmtree(record["data_dir"], ignore_errors=True)
        return record

    def settings_for(self, name: str) -> Settings:
        r = self.get(name)
        # Explicit init kwargs outrank environment variables in pydantic-settings,
        # so a stray RAGKIT_* var cannot leak into a collection's configuration.
        return Settings(
            data_dir=Path(r["data_dir"]),
            embedding_provider=r["embedding_provider"],
            embedding_model=r["embedding_model"],
            embedding_price_per_mtok=r["embedding_price_per_mtok"],
            chunking_strategy=r["chunking_strategy"],
            chunk_target_tokens=r["chunk_target_tokens"],
            chunk_overlap_tokens=r["chunk_overlap_tokens"],
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_collections.py -v`
Expected: all PASS

- [ ] **Step 5: Lint and commit**

```bash
uv run ruff check .
git add rag_kit/collections.py tests/test_collections.py
git commit -m "feat: named-collection store (registry, scoped data dirs, deletion)"
```

---

### Task 2: Collection store — `settings_for` and pruning

**Files:**
- Modify: `rag_kit/collections.py` (already written in Task 1 — this task only adds tests proving `settings_for` and pruning behave; if Task 1 was committed as specified, no production edits are needed)
- Test: `tests/test_collections.py`

**Interfaces:**
- Consumes: `CollectionStore` from Task 1.
- Produces: verified `settings_for(name) -> Settings` contract relied on by Tasks 4–6.

- [ ] **Step 1: Append the failing tests**

```python
# append to tests/test_collections.py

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
```

- [ ] **Step 2: Run tests**

Run: `uv run pytest tests/test_collections.py -v`
Expected: PASS (Task 1's implementation already covers both). If either fails, fix `rag_kit/collections.py` until green — the test is the contract.

- [ ] **Step 3: Commit**

```bash
uv run ruff check .
git add tests/test_collections.py
git commit -m "test: settings_for env isolation and registry pruning"
```

---

### Task 3: MCP dependency, server skeleton, `list_models` + `list_collections`

**Files:**
- Modify: `pyproject.toml`
- Create: `rag_kit/mcp_server.py`
- Test: `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `CollectionStore`, `CollectionError` (Task 1); `SqliteRegistry(db_path)`, `.list_documents()`, `.list_runs(limit)`, `.close()`.
- Produces (relied on by Tasks 4–6 and the plugin):
  - module-level `mcp = FastMCP("rag-kit")` and `main() -> None`
  - `_store() -> CollectionStore` honoring `$RAGKIT_HOME`
  - `CURATED_MODELS: list[dict]` with keys `id, provider, price_per_mtok, dimension, note`
  - `_provider_for_model(model: str) -> tuple[str, str, float]` → `(provider, model_id, price_per_mtok)`
  - tools `list_models() -> dict`, `list_collections() -> dict`
  - console script `rag-kit-mcp`

- [ ] **Step 1: Add the dependency and entry point**

In `pyproject.toml`, change the optional-dependencies / dependency-groups sections and add scripts:

```toml
[project.optional-dependencies]
local = ["sentence-transformers>=3.0"]
mcp = ["mcp>=1.2"]

[project.scripts]
rag-kit-mcp = "rag_kit.mcp_server:main"

[dependency-groups]
dev = ["pytest>=8.0", "ruff>=0.5", "mcp>=1.2"]
```

Run: `uv sync` — expected: installs `mcp` (dev group), no errors.

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_mcp_server.py
"""MCP tool functions, exercised directly (no MCP client needed)."""

from __future__ import annotations

import pytest

from rag_kit import mcp_server
from rag_kit.collections import CollectionError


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
```

Run: `uv run pytest tests/test_mcp_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag_kit.mcp_server'`

- [ ] **Step 3: Write the skeleton implementation**

```python
# rag_kit/mcp_server.py
"""MCP server exposing rag-kit as tools (library mode).

Wraps the existing pipeline (scanner -> indexer -> hybrid_search) behind MCP
tools over named collections (see rag_kit/collections.py). No web server is
involved; each tool builds services for the target collection's data_dir.

Run with the ``rag-kit-mcp`` console script (stdio transport). Collections
home is ``$RAGKIT_HOME`` or ``~/.rag-kit``.
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from rag_kit.collections import CollectionStore
from rag_kit.store.sqlite import SqliteRegistry

#: Curated OpenRouter models (plus the offline option). Prices are USD/MTok;
#: this is data — update freely as the market moves.
CURATED_MODELS = [
    {
        "id": "openai/text-embedding-3-small",
        "provider": "openai_compatible",
        "price_per_mtok": 0.02,
        "dimension": 1536,
        "note": "Default. Strong quality for the cost; fine for most corpora.",
    },
    {
        "id": "openai/text-embedding-3-large",
        "provider": "openai_compatible",
        "price_per_mtok": 0.13,
        "dimension": 3072,
        "note": "Higher retrieval quality, ~6x the cost of -small.",
    },
    {
        "id": "qwen/qwen3-embedding-8b",
        "provider": "openai_compatible",
        "price_per_mtok": 0.01,
        "dimension": 4096,
        "note": "Strong multilingual performance, very cheap.",
    },
    {
        "id": "local",
        "provider": "local",
        "price_per_mtok": 0.0,
        "dimension": 384,
        "note": "all-MiniLM-L6-v2 on-device: $0, fully offline; needs "
        "`uv sync --extra local`. Lower quality than API models.",
    },
]

_DEFAULT_PRICE_PER_MTOK = 0.02

mcp = FastMCP("rag-kit")


def _store() -> CollectionStore:
    return CollectionStore(Path(os.environ.get("RAGKIT_HOME", "~/.rag-kit")))


def _provider_for_model(model: str) -> tuple[str, str, float]:
    """Map a model choice to (embedding_provider, model_id, price_per_mtok)."""
    if model == "local":
        return "local", "all-MiniLM-L6-v2", 0.0
    if model == "fake":  # deterministic test provider
        return "fake", "fake", 0.0
    for entry in CURATED_MODELS:
        if entry["id"] == model:
            return "openai_compatible", model, entry["price_per_mtok"]
    return "openai_compatible", model, _DEFAULT_PRICE_PER_MTOK


def list_models() -> dict:
    """Curated embedding models with prices, plus how to use any other model."""
    return {
        "models": CURATED_MODELS,
        "note": (
            "Any OpenRouter embedding model ID is accepted, not just these; unknown IDs "
            "use a default price of $0.02/MTok for estimates, so the cost preview may be "
            "off. 'local' runs on-device with no API key."
        ),
    }


def list_collections() -> dict:
    """All known collections with config, document counts, and last-indexed time."""
    records, pruned = _store().list()
    collections = []
    for r in records:
        registry = SqliteRegistry(Path(r["data_dir"]) / "registry.db")
        try:
            doc_count = len(registry.list_documents())
            runs = registry.list_runs(limit=1)
        finally:
            registry.close()
        collections.append(
            {**r, "doc_count": doc_count,
             "last_indexed": runs[0]["finished_at"] if runs else None}
        )
    return {"collections": collections, "pruned": pruned}


def main() -> None:
    for fn in _TOOLS:
        mcp.tool()(fn)
    mcp.run()


_TOOLS = [list_models, list_collections]
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_mcp_server.py -v`
Expected: all PASS

- [ ] **Step 5: Smoke-test the console script and commit**

Run: `timeout 3 uv run rag-kit-mcp < /dev/null; echo "exit=$?"`
Expected: starts and exits on closed stdin without a traceback (exit 0 or 124).

```bash
uv run ruff check .
git add pyproject.toml uv.lock rag_kit/mcp_server.py tests/test_mcp_server.py
git commit -m "feat: MCP server skeleton with list_models and list_collections"
```

---

### Task 4: `create_collection` tool (register + plan + cost, no embedding)

**Files:**
- Modify: `rag_kit/mcp_server.py`
- Test: `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `CollectionStore.create/settings_for`, `SqliteRegistry.add_watched_folder(path, include, exclude)`, `Indexer(settings, registry, vectors, embedder, chunker).plan() -> IndexPlan` (plan touches only settings + registry + scanner, so vectors/embedder/chunker may be `None`).
- Produces: tool `create_collection(name, folders, scope="local", model="openai/text-embedding-3-small", chunking="sentence", target_tokens=800, include="", exclude="") -> dict` returning `{"collection": record, "plan": {...}, "next_step": str}`.

- [ ] **Step 1: Append the failing tests**

```python
# append to tests/test_mcp_server.py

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
```

Run: `uv run pytest tests/test_mcp_server.py -v`
Expected: new tests FAIL — `AttributeError: ... no attribute 'create_collection'`

- [ ] **Step 2: Implement**

Add to `rag_kit/mcp_server.py` (imports at top of file):

```python
from rag_kit.indexer import Indexer
```

```python
def create_collection(
    name: str,
    folders: list[str],
    scope: str = "local",
    model: str = "openai/text-embedding-3-small",
    chunking: str = "sentence",
    target_tokens: int = 800,
    include: str = "",
    exclude: str = "",
) -> dict:
    """Register a named collection and return its index plan + cost estimate.

    Embeds NOTHING — call index_collection to build the index. scope='local'
    stores the index inside the folder (.rag-kit/<name>); 'global' stores it
    under the rag-kit home. include/exclude are comma-separated glob patterns
    applied to every folder.
    """
    provider, model_id, price = _provider_for_model(model)
    folder_specs = [
        {"path": str(Path(f).expanduser().resolve()), "include": include, "exclude": exclude}
        for f in folders
    ]
    store = _store()
    record = store.create(
        name=name, folders=folder_specs, scope=scope, embedding_provider=provider,
        embedding_model=model_id, embedding_price_per_mtok=price,
        chunking_strategy=chunking, chunk_target_tokens=target_tokens,
    )
    settings = store.settings_for(name)
    registry = SqliteRegistry(settings.data_dir / "registry.db")
    try:
        for f in folder_specs:
            registry.add_watched_folder(f["path"], f["include"], f["exclude"])
        # plan() reads only settings + registry + the scanner, so the heavy
        # services (vectors, embedder, chunker) are not built here.
        plan = Indexer(settings, registry, None, None, None).plan()
    finally:
        registry.close()
    return {
        "collection": record,
        "plan": {
            "new": len(plan.new),
            "modified": len(plan.modified),
            "deleted": len(plan.deleted),
            "unchanged": len(plan.unchanged),
            "estimated_tokens": plan.estimated_tokens,
            "estimated_cost_usd": round(plan.estimated_cost_usd, 6),
        },
        "next_step": (
            "Nothing has been embedded yet. Confirm the cost with the user, then call "
            "index_collection to build the index."
        ),
    }
```

And extend the registration list at the bottom:

```python
_TOOLS = [list_models, list_collections, create_collection]
```

Note: `create_collection` validation failures (bad name/scope/chunking, missing folder,
duplicate) all come from `CollectionStore.create` raising `CollectionError` — no extra
validation code here.

- [ ] **Step 3: Run tests, lint, commit**

Run: `uv run pytest tests/test_mcp_server.py -v` — expected: all PASS

```bash
uv run ruff check .
git add rag_kit/mcp_server.py tests/test_mcp_server.py
git commit -m "feat: create_collection MCP tool (register + plan, no embedding)"
```

---

### Task 5: `index_collection` tool

**Files:**
- Modify: `rag_kit/mcp_server.py`
- Test: `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `get_provider(settings)`, `get_chunker(strategy, target_tokens, overlap_tokens, embedder=...)`, `ChromaVectorStore(path)`, `Indexer.run(full_rebuild=...) -> dict` (raises `IncompatibleCollectionError` on fingerprint mismatch), `CollectionError`.
- Produces: tool `index_collection(name, full_rebuild=False) -> dict` returning `{"counts": {...}}`.

- [ ] **Step 1: Append the failing tests**

```python
# append to tests/test_mcp_server.py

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
```

Run: `uv run pytest tests/test_mcp_server.py -v`
Expected: new tests FAIL — no attribute `index_collection`

- [ ] **Step 2: Implement**

Add imports:

```python
from rag_kit.chunkers import get_chunker
from rag_kit.embeddings import get_provider
from rag_kit.indexer import IncompatibleCollectionError, Indexer
from rag_kit.store.chroma import ChromaVectorStore
```

```python
def _services(settings):
    """Build the full pipeline for one collection (mirrors web.app wiring)."""
    registry = SqliteRegistry(settings.data_dir / "registry.db")
    vectors = ChromaVectorStore(settings.data_dir / "chroma")
    embedder = get_provider(settings)
    chunker = get_chunker(
        settings.chunking_strategy, settings.chunk_target_tokens,
        settings.chunk_overlap_tokens, embedder=embedder,
    )
    return registry, vectors, embedder, Indexer(settings, registry, vectors, embedder, chunker)


def index_collection(name: str, full_rebuild: bool = False) -> dict:
    """Run the index for a collection (parse -> chunk -> embed -> store).

    Incremental by default: unchanged files are skipped, deleted files removed.
    full_rebuild re-embeds everything (required after a config change).
    """
    settings = _store().settings_for(name)
    registry, _vectors, _embedder, indexer = _services(settings)
    try:
        counts = indexer.run(full_rebuild=full_rebuild)
    except IncompatibleCollectionError as exc:
        raise CollectionError(
            f"{exc} Re-run with full_rebuild=true to rebuild this collection, or create a "
            "sibling collection to keep the existing index."
        ) from exc
    finally:
        registry.close()
    return {"counts": counts}
```

Note for the mismatch test: `settings_for` reads the registry record, so hand-editing
`chunking_strategy` there makes the next run's fingerprint differ from the one stored in
SQLite after the first index — exactly the real-world drift case.

Extend registration:

```python
_TOOLS = [list_models, list_collections, create_collection, index_collection]
```

Also add `CollectionError` to the imports from `rag_kit.collections` in `mcp_server.py`:

```python
from rag_kit.collections import CollectionError, CollectionStore
```

- [ ] **Step 3: Run tests, lint, commit**

Run: `uv run pytest tests/test_mcp_server.py -v` — expected: all PASS

```bash
uv run ruff check .
git add rag_kit/mcp_server.py tests/test_mcp_server.py
git commit -m "feat: index_collection MCP tool with actionable fingerprint errors"
```

---

### Task 6: `search` and `delete_collection` tools

**Files:**
- Modify: `rag_kit/mcp_server.py`
- Test: `tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `hybrid_search(query, settings, registry, vectors, embedder) -> list[SearchResult]` (fields: `chunk_id, doc_id, path, title, heading, text, score, matched_by`), `registry.get_chunks(ids) -> list[dict]` (keys incl. `chunk_index, start_offset, end_offset, token_count, page`), `Settings.model_copy(update={...})`, `CollectionStore.delete`.
- Produces: tools `search(collection, query, top_k=None) -> dict`, `delete_collection(name) -> dict`.

- [ ] **Step 1: Append the failing tests**

```python
# append to tests/test_mcp_server.py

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
```

Run: `uv run pytest tests/test_mcp_server.py -v`
Expected: new tests FAIL — no attribute `search`

- [ ] **Step 2: Implement**

Add import:

```python
from rag_kit.search import hybrid_search
```

```python
_SNIPPET_CHARS = 400


def search(collection: str, query: str, top_k: int | None = None) -> dict:
    """Hybrid (vector + keyword) search over a collection.

    Results carry full provenance: path, title, heading, offsets, and whether
    each hit matched semantically, by keyword, or both.
    """
    store = _store()
    settings = store.settings_for(collection)
    if top_k is not None:
        settings = settings.model_copy(update={"top_k": top_k})
    registry, vectors, embedder, _indexer = _services(settings)
    try:
        hits = hybrid_search(query, settings, registry, vectors, embedder)
        rows = {r["chunk_id"]: r for r in registry.get_chunks([h.chunk_id for h in hits])}
    finally:
        registry.close()
    results = []
    for rank, h in enumerate(hits, start=1):
        row = rows.get(h.chunk_id, {})
        results.append({
            "rank": rank,
            "score": round(h.score, 4),
            "matched_by": sorted(h.matched_by),
            "path": h.path,
            "title": h.title,
            "heading": h.heading,
            "snippet": h.text[:_SNIPPET_CHARS],
            "text": h.text,
            "chunk_index": row.get("chunk_index"),
            "page": row.get("page"),
            "start_offset": row.get("start_offset"),
            "end_offset": row.get("end_offset"),
            "token_count": row.get("token_count"),
        })
    return {"results": results, "collection": collection, "query": query}


def delete_collection(name: str) -> dict:
    """Delete a collection's index and registry entry. Source files are untouched."""
    record = _store().delete(name)
    return {
        "deleted": name,
        "removed_index_dir": record["data_dir"],
        "note": "Watched source files were not touched.",
    }
```

Final registration list:

```python
_TOOLS = [
    list_models,
    list_collections,
    create_collection,
    index_collection,
    search,
    delete_collection,
]
```

- [ ] **Step 3: Run the full suite, lint, commit**

Run: `uv run pytest -q` — expected: all tests pass (original 162 + new ones)

```bash
uv run ruff check .
git add rag_kit/mcp_server.py tests/test_mcp_server.py
git commit -m "feat: search and delete_collection MCP tools"
```

---

### Task 7: Plugin packaging (marketplace, manifest, MCP config) + README

**Files:**
- Create: `.claude-plugin/marketplace.json`
- Create: `claude-plugin/.claude-plugin/plugin.json`
- Create: `claude-plugin/.mcp.json`
- Modify: `README.md` (add a section after "Quickstart")

**Interfaces:**
- Consumes: the `rag-kit-mcp` console script (Task 3) and the `mcp` extra.
- Produces: an installable plugin — `/plugin marketplace add olivermorgan2/rag-kit` → `/plugin install rag-kit@rag-kit`.

- [ ] **Step 1: Write `.claude-plugin/marketplace.json`** (repo root)

```json
{
  "name": "rag-kit",
  "owner": { "name": "Oliver Morgan" },
  "plugins": [
    {
      "name": "rag-kit",
      "source": "./claude-plugin",
      "description": "Local-document RAG: create, index, and search named collections of your folders from Claude."
    }
  ]
}
```

- [ ] **Step 2: Write `claude-plugin/.claude-plugin/plugin.json`**

```json
{
  "name": "rag-kit",
  "description": "Local-document RAG: index folders into named collections (global or per-folder, any OpenRouter embedding model or fully local) and run hybrid semantic + keyword search with provenance.",
  "version": "0.1.0",
  "author": { "name": "Oliver Morgan" }
}
```

- [ ] **Step 3: Write `claude-plugin/.mcp.json`**

```json
{
  "mcpServers": {
    "rag-kit": {
      "command": "uvx",
      "args": [
        "--from",
        "rag-kit[mcp] @ git+https://github.com/olivermorgan2/rag-kit",
        "rag-kit-mcp"
      ]
    }
  }
}
```

- [ ] **Step 4: Add the README section** (after the Quickstart section)

```markdown
## Use from Claude (plugin)

rag-kit ships as a Claude Code plugin: a skill that walks you through setup plus an
MCP server exposing collections as tools (`create_collection`, `index_collection`,
`search`, ...). One install works in every project — no cloning:

    /plugin marketplace add olivermorgan2/rag-kit
    /plugin install rag-kit@rag-kit

Requires [`uv`](https://docs.astral.sh/uv/) (the MCP server is fetched and run via
`uvx`). Set `OPENROUTER_API_KEY` in your environment, or choose the fully local
embedding model during setup. Collections can be **global** (`~/.rag-kit/`) or
**local** to a folder (`<folder>/.rag-kit/`), and each collection picks its own
embedding model and chunking strategy — so you can index many folders, or the same
folder several ways, side by side.
```

- [ ] **Step 5: Validate JSON and commit**

Run: `python3 -c "import json,glob; [json.load(open(p)) for p in ['.claude-plugin/marketplace.json','claude-plugin/.claude-plugin/plugin.json','claude-plugin/.mcp.json']]; print('json ok')"`
Expected: `json ok`

```bash
git add .claude-plugin claude-plugin README.md
git commit -m "feat: Claude Code plugin packaging (marketplace, manifest, MCP config)"
```

---

### Task 8: The skill — `claude-plugin/skills/rag-kit/SKILL.md`

**Files:**
- Create: `claude-plugin/skills/rag-kit/SKILL.md`

**Interfaces:**
- Consumes: the six MCP tools (Tasks 3–6) by name, exactly as registered: `list_models`, `list_collections`, `create_collection`, `index_collection`, `search`, `delete_collection`.

- [ ] **Step 1: Write the skill**

````markdown
---
name: rag-kit
description: Use when the user wants to set up a RAG over local files, index a folder of documents, search/ask questions of their indexed documents, or manage rag-kit collections (create, list, reindex, delete). Triggers include "index this folder", "build a RAG", "ask my book/docs/notes", "search my documents".
---

# rag-kit: local-document RAG collections

rag-kit indexes local folders (md / txt / pdf / docx) into named **collections** and
serves hybrid semantic + keyword search with file- and section-level provenance. The
MCP server (`rag-kit` in your tools) does the work; this skill is the operating manual.

## Core model

- A **collection** = folders + one embedding model + one chunking strategy + a private
  index. Different models/chunking = sibling collections that coexist.
- **Scope**: `local` (index lives in `<folder>/.rag-kit/<name>`, moves with the
  project) or `global` (lives in `~/.rag-kit/`, can watch many folders anywhere).
- Indexing costs money only for API models (fractions of a cent per book-sized
  corpus); `local` is $0 and offline. Cost is always previewed before embedding.

## Setup flow (first collection in a folder)

Ask one question at a time; recommend defaults instead of interrogating.

1. **Key check.** If using an API model, `OPENROUTER_API_KEY` must be set in the
   user's environment. If it is missing, offer: (a) fully local model — no key, $0,
   works offline; or (b) pause so the user can set a key (https://openrouter.ai/keys).
2. **Scope + name.** Default: `local` scope, collection named after the folder
   (lowercase, hyphens). Offer `global` if the user wants to search it from anywhere
   or watch several folders. For local scope, suggest adding `.rag-kit/` to
   `.gitignore`.
3. **Model.** Call `list_models` and show the table. Default
   `openai/text-embedding-3-small`. Any other OpenRouter embedding model ID is
   accepted (warn: cost preview uses a default price for unknown IDs).
4. **Chunking.** `structure` for heading-rich markdown/docx; `sentence` otherwise
   (the default). Note: when sections already fit inside the target size the two
   produce identical chunks, so don't agonize. `semantic` costs extra API calls;
   `token` is a baseline — neither is a default recommendation.
5. **Create + confirm cost.** Call `create_collection`. Show the returned plan
   (file counts, estimated tokens, estimated cost) and get explicit user confirmation
   before proceeding. Nothing is embedded until the next step.
6. **Index.** Call `index_collection`. Report the counts (files, chunks, tokens,
   failures).
7. **Prove it.** Run one `search` with a question the corpus should answer and show
   the top hit with its `path › heading`.

## Answering questions ("ask my docs")

1. `search(collection, query)` — reformulate the user's question into a short
   keyword-rich query when helpful; hybrid search's keyword leg works best with
   content words, not full sentences.
2. Synthesize the answer **only from returned chunks**. Cite every claim with
   `path › heading`. If the results clearly don't contain the answer, say so —
   scores are rank-normalized (top hit is always 1.0), so judge relevance from the
   text, never from the score.
3. Several collections? Check `list_collections` and pick the one whose folders
   match the current working directory; ask only when genuinely ambiguous.

## Changing model or chunking

Never mutate in place. Create a **sibling collection** with the new config
(`create_collection` with a new name), show the cost, index it, and let the user
compare and `delete_collection` the loser. If `index_collection` errors with a
fingerprint mismatch, follow its message: `full_rebuild=true` or a new collection.

## Failure modes

- **Missing API key** → offer the local model or pause for key setup (step 1).
- **"Unknown collection"** → `list_collections`, show what exists.
- **Empty search results** → confirm the collection was indexed (`doc_count` > 0);
  try a reformulated query; check the folder's include/exclude patterns.
- **Pruned collections** in `list_collections` output → tell the user their index
  data was deleted on disk; recreate + reindex if still wanted.
````

- [ ] **Step 2: Commit**

```bash
git add claude-plugin/skills/rag-kit/SKILL.md
git commit -m "feat: rag-kit skill (guided setup + ask-your-docs patterns)"
```

---

### Task 9: Full verification + manual acceptance

**Files:** none created; verification only.

- [ ] **Step 1: Full suite + lint**

Run: `uv run pytest -q && uv run ruff check .`
Expected: all tests pass, no lint errors.

- [ ] **Step 2: Manual MCP round trip against the book corpus**

```bash
uv run python - <<'EOF'
import json, os
os.environ["RAGKIT_HOME"] = "/tmp/ragkit-accept-home"
from rag_kit import mcp_server
book = "/Users/olivermorgan/Documents/Oliver/projects/test-projects/book-markdown"
print(json.dumps(mcp_server.create_collection(
    name="book-accept", folders=[book], scope="global", model="fake",
    chunking="structure", include="ch*.md")["plan"], indent=2))
print(json.dumps(mcp_server.index_collection("book-accept")["counts"], indent=2))
out = mcp_server.search("book-accept", "stop the line jidoka defect")
print(out["results"][0]["path"], "›", out["results"][0]["heading"])
print(json.dumps(mcp_server.delete_collection("book-accept"), indent=2))
EOF
```

Expected: plan shows 18 new files; counts show 18 new / 160 chunks; top search hit is
`ch05-quality-management-jidoka.md › Stop the Line When You Detect a Defect`; delete
succeeds.

- [ ] **Step 3: Local plugin install smoke test (requires user)**

Ask the user to run, in Claude Code:

```
/plugin marketplace add /Users/olivermorgan/Documents/Oliver/projects/test-projects/book-markdown/rag-kit
/plugin install rag-kit@rag-kit
```

then restart and confirm the `rag-kit` MCP tools appear and `list_models` responds.
(The uvx-from-GitHub path in `.mcp.json` can only be fully verified after the branch
is pushed; note this to the user.)

- [ ] **Step 4: Commit any fixes; report**

```bash
git status --short   # expect clean (or commit fixes with descriptive messages)
```
