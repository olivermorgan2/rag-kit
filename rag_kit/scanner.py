"""Folder walking, include/exclude filtering, hashing, and change classification.

Implements PRD FR-1 (source selection) and FR-2 (file scanning and change
detection). The scanner is pure discovery: it never touches the registry or
parses files — it reports what is on disk and how it differs from what the
registry last recorded.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from pathlib import Path

from rag_kit.config import Settings
from rag_kit.types import FileChange, ScannedFile

#: Extensions indexed when a watched folder has no explicit include patterns.
DEFAULT_EXTENSIONS: tuple[str, ...] = ("md", "txt", "pdf", "docx")

_HASH_BLOCK_SIZE = 1 << 20  # 1 MiB read blocks while hashing


def hash_file(path: Path) -> str:
    """SHA-256 hex digest of a file's contents, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(_HASH_BLOCK_SIZE):
            digest.update(block)
    return digest.hexdigest()


def _parse_patterns(raw: str) -> list[str]:
    """Split a comma-separated pattern string into glob patterns.

    A bare extension ("md" or ".md") is shorthand for "*.md".
    """
    patterns: list[str] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if not any(ch in part for ch in "*?[/."):
            part = f"*.{part}"
        elif part.startswith(".") and not any(ch in part[1:] for ch in "*?[/."):
            part = f"*{part}"
        patterns.append(part)
    return patterns


def _matches(name: str, rel_path: str, patterns: list[str]) -> bool:
    """True if any pattern matches the file name or its root-relative path."""
    return any(
        fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_path, pat) for pat in patterns
    )


def scan_roots(roots: list[dict], settings: Settings) -> list[ScannedFile]:
    """Walk each watched root and return every indexable file found.

    Each root dict carries ``path``, ``include``, and ``exclude`` keys where
    include/exclude are comma-separated glob patterns. An empty include means
    the default supported extensions (md, txt, pdf, docx).

    Skips hidden files and directories (unless ``settings.include_hidden``),
    files larger than ``settings.max_file_size_mb``, and symlinks that resolve
    outside their root. Symlinked directories are never followed (loop safety);
    a file reachable through several roots is reported once.
    """
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    seen: set[Path] = set()
    results: list[ScannedFile] = []

    for spec in roots:
        root = Path(spec.get("path", "")).expanduser()
        if not root.is_dir():
            continue
        resolved_root = root.resolve()
        include = _parse_patterns(spec.get("include", ""))
        exclude = _parse_patterns(spec.get("exclude", ""))

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if not settings.include_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            dirnames.sort()  # deterministic walk order

            for name in sorted(filenames):
                if not settings.include_hidden and name.startswith("."):
                    continue

                path = Path(dirpath) / name
                rel = path.relative_to(root).as_posix()
                file_type = path.suffix.lower().lstrip(".")

                if include:
                    if not _matches(name, rel, include):
                        continue
                elif file_type not in DEFAULT_EXTENSIONS:
                    continue
                if exclude and _matches(name, rel, exclude):
                    continue

                if path.is_symlink():
                    target = path.resolve()
                    if not (target.is_file() and target.is_relative_to(resolved_root)):
                        continue

                try:
                    stat = path.stat()
                except OSError:
                    continue  # vanished between listing and stat
                if stat.st_size > max_bytes:
                    continue

                real = path.resolve()
                if real in seen:
                    continue

                try:
                    file_hash = hash_file(path)
                except OSError:
                    continue  # vanished or unreadable between stat and hashing
                seen.add(real)

                results.append(
                    ScannedFile(
                        path=path,
                        source_root=root,
                        file_type=file_type,
                        size=stat.st_size,
                        modified_at=stat.st_mtime,
                        file_hash=file_hash,
                    )
                )

    return results


def classify_changes(
    scanned: list[ScannedFile], known: dict[str, tuple[str, float]]
) -> dict[FileChange, list]:
    """Classify scanned files against the registry state.

    ``known`` maps path -> (file_hash, modified_at) as last recorded. Returns a
    dict with all four FileChange keys always present:

    - NEW / MODIFIED / UNCHANGED map to lists of ScannedFile
    - DELETED maps to the list of registry paths absent on disk

    An unchanged mtime is trusted as a fast pre-check: the file is classified
    UNCHANGED without consulting the content hash. Hashes decide only when the
    mtime differs (e.g. a file touched but not rewritten stays UNCHANGED).
    """
    changes: dict[FileChange, list] = {
        FileChange.NEW: [],
        FileChange.MODIFIED: [],
        FileChange.UNCHANGED: [],
        FileChange.DELETED: [],
    }

    on_disk: set[str] = set()
    for f in scanned:
        key = str(f.path)
        on_disk.add(key)
        state = known.get(key)
        if state is None:
            changes[FileChange.NEW].append(f)
            continue
        known_hash, known_mtime = state
        if f.modified_at == known_mtime or f.file_hash == known_hash:
            changes[FileChange.UNCHANGED].append(f)
        else:
            changes[FileChange.MODIFIED].append(f)

    changes[FileChange.DELETED] = [path for path in known if path not in on_disk]
    return changes
