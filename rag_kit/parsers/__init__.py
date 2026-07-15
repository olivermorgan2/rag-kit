"""Parser registry (FR-3).

One parser per supported file type. ``get_parser`` imports lazily so that a
missing optional format dependency never breaks imports of the package itself.
"""

from __future__ import annotations

import re

from rag_kit.parsers.base import Parser

SUPPORTED_TYPES = {"md", "txt", "pdf", "docx"}


def normalize_text(text: str) -> str:
    """Normalize whitespace: strip trailing spaces, collapse >2 blank lines."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def get_parser(file_type: str) -> Parser | None:
    """Return a parser instance for a file type ("md", "txt", ...), or None."""
    ft = file_type.lower().lstrip(".")
    if ft == "md":
        from rag_kit.parsers.markdown import MarkdownParser

        return MarkdownParser()
    if ft == "txt":
        from rag_kit.parsers.text import TextParser

        return TextParser()
    if ft == "pdf":
        from rag_kit.parsers.pdf import PdfParser

        return PdfParser()
    if ft == "docx":
        from rag_kit.parsers.docx import DocxParser

        return DocxParser()
    return None
