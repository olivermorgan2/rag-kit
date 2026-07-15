"""Shared data types passed between pipeline stages.

Every module communicates through these types; keep them plain and serializable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class FileChange(str, Enum):
    NEW = "new"
    MODIFIED = "modified"
    DELETED = "deleted"
    UNCHANGED = "unchanged"


@dataclass
class ScannedFile:
    """A file discovered on disk by the scanner."""

    path: Path
    source_root: Path
    file_type: str  # extension without dot, lowercased: "md", "txt", "pdf", "docx"
    size: int
    modified_at: float  # POSIX mtime
    file_hash: str  # sha256 hex digest


@dataclass
class Section:
    """A contiguous run of text under one heading (or page)."""

    text: str
    heading: str | None = None
    page: int | None = None


@dataclass
class ParsedDocument:
    """Normalized output of a parser."""

    title: str | None
    sections: list[Section]

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())


@dataclass
class Chunk:
    """A retrieval unit produced by a chunker.

    Offsets index into the concatenation order of the parsed sections; they exist
    so the UI can show chunk boundaries, not for byte-exact reconstruction.
    """

    text: str
    chunk_index: int
    heading: str | None = None
    page: int | None = None
    start_offset: int = 0
    end_offset: int = 0
    token_count: int = 0


@dataclass
class SearchResult:
    """One ranked hit returned by hybrid search."""

    chunk_id: str
    doc_id: str
    path: str
    title: str | None
    heading: str | None
    text: str
    score: float
    matched_by: set[str] = field(default_factory=set)  # {"vector"}, {"keyword"}, or both
