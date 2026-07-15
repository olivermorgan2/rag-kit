"""DOCX parser via python-docx: sections split on Heading-style paragraphs (FR-3)."""

from __future__ import annotations

from pathlib import Path

import docx

from rag_kit.parsers import normalize_text
from rag_kit.parsers.base import ParseError
from rag_kit.types import ParsedDocument, Section


def _is_heading(paragraph) -> bool:
    style = paragraph.style
    name = (style.name or "") if style is not None else ""
    return name.lower().startswith("heading") or name.lower() == "title"


class DocxParser:
    def parse(self, path: Path) -> ParsedDocument:
        try:
            document = docx.Document(str(path))
        except Exception as exc:  # PackageNotFoundError, BadZipFile, OSError, ...
            raise ParseError(f"Cannot open DOCX {path}: {exc}") from exc

        try:
            sections: list[Section] = []
            heading: str | None = None
            first_heading: str | None = None
            buf: list[str] = []

            def flush() -> None:
                nonlocal buf
                text = normalize_text("\n\n".join(buf))
                if text or heading:
                    sections.append(Section(text=text, heading=heading))
                buf = []

            for paragraph in document.paragraphs:
                para_text = paragraph.text.strip()
                if _is_heading(paragraph):
                    flush()
                    heading = para_text or None
                    if first_heading is None and heading:
                        first_heading = heading
                elif para_text:
                    buf.append(para_text)
            flush()

            core_title = (document.core_properties.title or "").strip()
            title = core_title or first_heading or path.stem
            return ParsedDocument(title=title, sections=sections)
        except ParseError:
            raise
        except Exception as exc:  # defensive: parsers must only raise ParseError
            raise ParseError(f"Cannot parse DOCX {path}: {exc}") from exc
