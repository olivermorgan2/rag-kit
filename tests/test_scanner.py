"""Tests for rag_kit.scanner: folder walking, filtering, hashing, change detection."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from rag_kit.config import Settings
from rag_kit.scanner import classify_changes, hash_file, scan_roots
from rag_kit.types import FileChange, ScannedFile


@pytest.fixture()
def settings() -> Settings:
    return Settings(max_file_size_mb=1, include_hidden=False, _env_file=None)


def make_root(tmp_path: Path, files: dict[str, str | bytes]) -> Path:
    root = tmp_path / "root"
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content)
    return root


def spec(root: Path, include: str = "", exclude: str = "") -> dict:
    return {"path": str(root), "include": include, "exclude": exclude}


def paths_of(scanned: list[ScannedFile], root: Path) -> set[str]:
    return {f.path.relative_to(root).as_posix() for f in scanned}


class TestScanRoots:
    def test_default_include_supports_md_txt_pdf_docx_only(self, tmp_path, settings):
        root = make_root(
            tmp_path,
            {
                "a.md": "alpha",
                "b.txt": "beta",
                "c.pdf": "pdf-bytes",
                "d.docx": "docx-bytes",
                "e.py": "print('no')",
                "f.log": "nope",
                "sub/g.MD": "case-insensitive extension",
            },
        )
        found = paths_of(scan_roots([spec(root)], settings), root)
        assert found == {"a.md", "b.txt", "c.pdf", "d.docx", "sub/g.MD"}

    def test_include_globs_override_defaults(self, tmp_path, settings):
        root = make_root(tmp_path, {"a.md": "x", "b.txt": "y", "c.pdf": "z"})
        found = paths_of(scan_roots([spec(root, include="*.md, *.txt")], settings), root)
        assert found == {"a.md", "b.txt"}

    def test_bare_extension_include_shorthand(self, tmp_path, settings):
        root = make_root(tmp_path, {"a.md": "x", "b.txt": "y"})
        found = paths_of(scan_roots([spec(root, include="md")], settings), root)
        assert found == {"a.md"}

    def test_exclude_globs_by_name_and_relative_path(self, tmp_path, settings):
        root = make_root(
            tmp_path,
            {
                "keep.md": "k",
                "skip.txt": "s",
                "drafts/inner.md": "d",
                "drafts/deep/nested.md": "n",
            },
        )
        scanned = scan_roots([spec(root, exclude="*.txt, drafts/*")], settings)
        assert paths_of(scanned, root) == {"keep.md"}

    def test_hidden_files_and_dirs_skipped_by_default(self, tmp_path, settings):
        root = make_root(
            tmp_path,
            {"visible.md": "v", ".hidden.md": "h", ".secret/inside.md": "i"},
        )
        assert paths_of(scan_roots([spec(root)], settings), root) == {"visible.md"}

    def test_hidden_included_when_setting_enabled(self, tmp_path):
        settings = Settings(max_file_size_mb=1, include_hidden=True, _env_file=None)
        root = make_root(
            tmp_path,
            {"visible.md": "v", ".hidden.md": "h", ".secret/inside.md": "i"},
        )
        found = paths_of(scan_roots([spec(root)], settings), root)
        assert found == {"visible.md", ".hidden.md", ".secret/inside.md"}

    def test_size_cap_skips_oversized_files(self, tmp_path, settings):
        root = make_root(
            tmp_path,
            {"small.txt": "tiny", "big.txt": b"x" * (1024 * 1024 + 1)},
        )
        assert paths_of(scan_roots([spec(root)], settings), root) == {"small.txt"}

    def test_symlink_outside_root_skipped_inside_kept(self, tmp_path, settings):
        outside = tmp_path / "outside.md"
        outside.write_text("outside content")
        root = make_root(tmp_path, {"real.md": "real"})
        (root / "link_out.md").symlink_to(outside)
        (root / "link_in.md").symlink_to(root / "real.md")

        found = paths_of(scan_roots([spec(root)], settings), root)
        assert "link_out.md" not in found
        # the in-root symlink and its target dedupe to a single entry
        assert len(found) == 1
        assert found <= {"real.md", "link_in.md"}

    def test_scanned_file_fields(self, tmp_path, settings):
        root = make_root(tmp_path, {"doc.md": "hello world"})
        (f,) = scan_roots([spec(root)], settings)
        assert f.path == root / "doc.md"
        assert f.source_root == root
        assert f.file_type == "md"
        assert f.size == len(b"hello world")
        assert f.modified_at == pytest.approx((root / "doc.md").stat().st_mtime)
        assert f.file_hash == hashlib.sha256(b"hello world").hexdigest()

    def test_missing_root_is_skipped(self, tmp_path, settings):
        assert scan_roots([spec(tmp_path / "nope")], settings) == []

    def test_multiple_roots_combined(self, tmp_path, settings):
        r1 = make_root(tmp_path / "one", {"a.md": "a"})
        r2 = make_root(tmp_path / "two", {"b.txt": "b"})
        scanned = scan_roots([spec(r1), spec(r2)], settings)
        assert {f.path.name for f in scanned} == {"a.md", "b.txt"}
        assert {f.source_root for f in scanned} == {r1, r2}


class TestHashFile:
    def test_matches_hashlib(self, tmp_path):
        p = tmp_path / "f.bin"
        p.write_bytes(b"\x00\x01payload" * 1000)
        assert hash_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()


class TestClassifyChanges:
    def make_scanned(self, path: str, file_hash: str, mtime: float) -> ScannedFile:
        return ScannedFile(
            path=Path(path),
            source_root=Path("/root"),
            file_type="md",
            size=10,
            modified_at=mtime,
            file_hash=file_hash,
        )

    def test_all_four_categories(self):
        scanned = [
            self.make_scanned("/root/new.md", "h-new", 100.0),
            self.make_scanned("/root/modified.md", "h-after", 200.0),
            self.make_scanned("/root/unchanged.md", "h-same", 300.0),
        ]
        known = {
            "/root/modified.md": ("h-before", 150.0),
            "/root/unchanged.md": ("h-same", 300.0),
            "/root/deleted.md": ("h-gone", 50.0),
        }
        changes = classify_changes(scanned, known)
        assert [f.path.name for f in changes[FileChange.NEW]] == ["new.md"]
        assert [f.path.name for f in changes[FileChange.MODIFIED]] == ["modified.md"]
        assert [f.path.name for f in changes[FileChange.UNCHANGED]] == ["unchanged.md"]
        assert changes[FileChange.DELETED] == ["/root/deleted.md"]

    def test_same_hash_different_mtime_is_unchanged(self):
        scanned = [self.make_scanned("/root/a.md", "h1", 999.0)]
        changes = classify_changes(scanned, {"/root/a.md": ("h1", 100.0)})
        assert changes[FileChange.MODIFIED] == []
        assert [f.path.name for f in changes[FileChange.UNCHANGED]] == ["a.md"]

    def test_same_mtime_short_circuits_hash_check(self):
        # mtime pre-check: identical mtime is trusted without comparing hashes
        scanned = [self.make_scanned("/root/a.md", "h-different", 100.0)]
        changes = classify_changes(scanned, {"/root/a.md": ("h-original", 100.0)})
        assert [f.path.name for f in changes[FileChange.UNCHANGED]] == ["a.md"]

    def test_empty_inputs(self):
        changes = classify_changes([], {})
        assert changes == {
            FileChange.NEW: [],
            FileChange.MODIFIED: [],
            FileChange.UNCHANGED: [],
            FileChange.DELETED: [],
        }

    def test_all_deleted(self):
        changes = classify_changes([], {"/root/x.md": ("h", 1.0)})
        assert changes[FileChange.DELETED] == ["/root/x.md"]

    def test_end_to_end_with_scan(self, tmp_path):
        settings = Settings(max_file_size_mb=1, include_hidden=False, _env_file=None)
        root = make_root(tmp_path, {"a.md": "one", "b.md": "two"})
        first = scan_roots([spec(root)], settings)
        known = {str(f.path): (f.file_hash, f.modified_at) for f in first}

        # modify a.md (with a bumped mtime), delete b.md, add c.md
        (root / "a.md").write_text("one changed")
        os.utime(root / "a.md", (0, known[str(root / "a.md")][1] + 10))
        (root / "b.md").unlink()
        (root / "c.md").write_text("three")

        changes = classify_changes(scan_roots([spec(root)], settings), known)
        assert [f.path.name for f in changes[FileChange.NEW]] == ["c.md"]
        assert [f.path.name for f in changes[FileChange.MODIFIED]] == ["a.md"]
        assert changes[FileChange.UNCHANGED] == []
        assert changes[FileChange.DELETED] == [str(root / "b.md")]


# --------------------------------------------------------------------- #
# per-file failure isolation during scanning
# --------------------------------------------------------------------- #


def test_unreadable_file_is_skipped_not_fatal(tmp_path, settings):
    """A file that stats fine but cannot be opened must not abort the scan."""
    if os.geteuid() == 0:
        pytest.skip("running as root: permission bits are not enforced")
    root = make_root(tmp_path, {"good.md": "readable", "locked.md": "unreadable"})
    (root / "locked.md").chmod(0o000)
    try:
        found = scan_roots([spec(root)], settings)
    finally:
        (root / "locked.md").chmod(0o644)
    assert paths_of(found, root) == {"good.md"}
