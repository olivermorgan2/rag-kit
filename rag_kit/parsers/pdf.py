"""PDF parser via pypdf: one section per page, page numbers retained (FR-3)."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from rag_kit.parsers import normalize_text
from rag_kit.parsers.base import ParseError
from rag_kit.types import ParsedDocument, Section


class PdfParser:
    def parse(self, path: Path) -> ParsedDocument:
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                # Try the empty owner/user password; anything else is unsupported.
                try:
                    decrypted = bool(reader.decrypt(""))
                except Exception:
                    decrypted = False
                if not decrypted:
                    raise ParseError(f"PDF is encrypted and cannot be read: {path}")

            title: str | None = None
            metadata = reader.metadata
            if metadata is not None and metadata.title:
                title = str(metadata.title).strip() or None
            if not title:
                title = path.stem

            sections: list[Section] = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = normalize_text(page.extract_text() or "")
                if text:
                    sections.append(Section(text=text, page=page_number))
            return ParsedDocument(title=title, sections=sections)
        except ParseError:
            raise
        except Exception as exc:  # pypdf raises a zoo of errors on corrupt input
            raise ParseError(f"Cannot parse PDF {path}: {exc}") from exc
