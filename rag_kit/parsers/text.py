"""Plain-text parser: the whole file becomes one section (FR-3)."""

from __future__ import annotations

from pathlib import Path

from rag_kit.parsers import normalize_text
from rag_kit.parsers.base import ParseError
from rag_kit.types import ParsedDocument, Section


def read_text_file(path: Path) -> str:
    """Read a file as UTF-8 text, replacing undecodable bytes; ParseError if unreadable."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ParseError(f"Cannot read {path}: {exc}") from exc
    return raw.decode("utf-8", errors="replace")


class TextParser:
    def parse(self, path: Path) -> ParsedDocument:
        text = normalize_text(read_text_file(path))
        sections = [Section(text=text)] if text else []
        return ParsedDocument(title=path.stem, sections=sections)
