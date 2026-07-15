"""Markdown parser: split on ATX headings, no external markdown library (FR-3).

Markdown syntax is stripped "lightly" — links become their text, emphasis and
inline-code markers are removed, fence lines are dropped (fenced code content
is kept) — so the stored text stays readable without a full renderer.
"""

from __future__ import annotations

import re
from pathlib import Path

from rag_kit.parsers import normalize_text
from rag_kit.parsers.base import ParseError
from rag_kit.parsers.text import read_text_file
from rag_kit.types import ParsedDocument, Section

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^(```|~~~)")

_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BOLD = re.compile(r"(\*\*|__)(.+?)\1")
_EMPHASIS = re.compile(r"(?<![\w*_])([*_])([^*_\n]+)\1(?![\w*_])")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?")


def _strip_inline(text: str) -> str:
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _BOLD.sub(r"\2", text)
    text = _EMPHASIS.sub(r"\2", text)
    text = _INLINE_CODE.sub(r"\1", text)
    return text


class MarkdownParser:
    def parse(self, path: Path) -> ParsedDocument:
        raw = read_text_file(path)
        try:
            return self._parse_text(raw, path)
        except ParseError:
            raise
        except Exception as exc:  # defensive: parsers must only raise ParseError
            raise ParseError(f"Failed to parse markdown {path}: {exc}") from exc

    def _parse_text(self, raw: str, path: Path) -> ParsedDocument:
        sections: list[Section] = []
        title: str | None = None
        heading: str | None = None
        buf: list[str] = []
        in_fence = False

        def flush() -> None:
            nonlocal buf
            text = normalize_text("\n".join(buf))
            if text or heading:
                sections.append(Section(text=text, heading=heading))
            buf = []

        for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if _FENCE.match(line):
                in_fence = not in_fence
                continue  # drop the fence line itself, keep the code content
            match = None if in_fence else _ATX_HEADING.match(line)
            if match:
                flush()
                heading = _strip_inline(match.group(2)).strip() or None
                if title is None and len(match.group(1)) == 1 and heading:
                    title = heading
                continue
            if in_fence:
                buf.append(line)
            else:
                buf.append(_strip_inline(_BLOCKQUOTE.sub("", line)))
        flush()

        return ParsedDocument(title=title or path.stem, sections=sections)
