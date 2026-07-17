"""Named collections: registry file, per-collection data dirs, Settings construction.

A collection pins (folders, embedding model, chunking strategy) to a private
rag_kit data_dir, so several collections — different models, different
chunking — coexist without touching each other. The registry lives at
``<home>/collections.json``; ``home`` is ``~/.rag-kit`` unless the caller
passes something else (the MCP server honors ``$RAGKIT_HOME``).
"""

from __future__ import annotations

import json
import os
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
        text = self.registry_path.read_text()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CollectionError(
                f"Collections registry {self.registry_path} is corrupt or not a JSON object "
                f"({exc}). Fix or delete that file and re-create your collections."
            ) from exc
        if not isinstance(payload, dict):
            raise CollectionError(
                f"Collections registry {self.registry_path} is corrupt or not a JSON object "
                f"(top-level value is {type(payload).__name__}, not an object). Fix or delete "
                "that file and re-create your collections."
            )
        return payload

    def _write(self, records: dict) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        # Multiple rag-kit MCP processes (one per Claude window) may share this
        # file; write to a temp file and os.replace() so readers never observe a
        # torn/partial write. Last-writer-wins races remain possible, which is
        # acceptable for a single-user tool.
        tmp_path = self.registry_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_path, self.registry_path)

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
            if not isinstance(f, dict) or not f.get("path"):
                raise CollectionError(
                    f"Each folder must be a dict with a non-empty 'path' key (got {f!r})."
                )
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
        data_dir = record["data_dir"]
        data_dir_path = Path(data_dir)
        looks_like_ours = data_dir_path.name == name and (
            data_dir_path.parent.name == ".rag-kit"
            or data_dir_path.parent == self.home / "collections"
        )
        if not looks_like_ours:
            raise CollectionError(
                f"Refusing to delete {data_dir!r}: it does not look like a rag-kit index "
                f"directory for collection {name!r}. If collections.json was hand-edited, fix "
                "the data_dir or remove the entry manually."
            )
        records = self._read()
        del records[name]
        self._write(records)
        try:
            shutil.rmtree(data_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise CollectionError(
                f"Removed the registry entry for {name!r} but could not delete {data_dir}: "
                f"{exc}. Remove it manually."
            ) from exc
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
