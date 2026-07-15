"""Sentence chunker (default strategy, PRD FR-4).

Packs whole sentences into chunks up to the target token size and never splits
mid-sentence — unless a single sentence alone exceeds the target, in which case
that sentence is hard-split at word boundaries.

This module also hosts the sentence-splitting helpers shared by the semantic
and structure strategies.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ParsedDocument, Section

#: Sections are joined with "\n\n" in ParsedDocument.full_text; offsets follow suit.
SECTION_SEPARATOR_LEN = 2

_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "etc",
    "vs",
    "cf",
    "al",
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "sr",
    "jr",
    "st",
    "fig",
    "no",
    "vol",
    "pp",
    "approx",
}

# A sentence boundary candidate: terminal punctuation followed by whitespace.
_BOUNDARY = re.compile(r"[.!?]+(?=\s)")
_WORD = re.compile(r"\S+")


def _is_abbreviation(text: str, punct_start: int) -> bool:
    """True when the token ending at punct_start is an abbreviation or initial."""
    match = re.search(r"(\S+)$", text[:punct_start])
    if not match:
        return False
    token = match.group(1).lower().strip("\"'()[]").rstrip(".")
    if len(token) == 1 and token.isalpha():  # initials like "J."
        return True
    return token in _ABBREVIATIONS


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of sentences in text, whitespace-trimmed, empties dropped."""
    raw: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if _is_abbreviation(text, match.start()):
            continue
        raw.append((start, match.end()))
        start = match.end()
    raw.append((start, len(text)))

    spans: list[tuple[int, int]] = []
    for s, e in raw:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def hard_split_span(text: str, start: int, end: int, target_tokens: int) -> list[tuple[int, int]]:
    """Split an oversized span at word boundaries into pieces of <= target_tokens."""
    pieces: list[tuple[int, int]] = []
    cur_start = cur_end = -1
    cur_tokens = 0
    for word in _WORD.finditer(text, start, end):
        word_tokens = estimate_tokens(word.group())
        if cur_start < 0:
            cur_start, cur_end, cur_tokens = word.start(), word.end(), word_tokens
        elif cur_tokens + word_tokens > target_tokens:
            pieces.append((cur_start, cur_end))
            cur_start, cur_end, cur_tokens = word.start(), word.end(), word_tokens
        else:
            cur_end = word.end()
            cur_tokens += word_tokens
    if cur_start >= 0:
        pieces.append((cur_start, cur_end))
    return pieces or [(start, end)]


def iter_sections_with_base(doc: ParsedDocument) -> Iterator[tuple[Section, int]]:
    """Yield each non-empty section with its offset base in the concatenated text.

    Bases match ParsedDocument.full_text, which joins non-empty sections with "\\n\\n".
    """
    base = 0
    for section in doc.sections:
        if not section.text.strip():
            continue
        yield section, base
        base += len(section.text) + SECTION_SEPARATOR_LEN


def pack_sentences(section: Section, base: int, target_tokens: int) -> list[Chunk]:
    """Greedily pack a section's sentences into chunks of <= target_tokens.

    chunk_index is left at 0; callers renumber across the whole document.
    """
    text = section.text
    spans: list[tuple[int, int]] = []
    for s, e in sentence_spans(text):
        if estimate_tokens(text[s:e]) > target_tokens:
            spans.extend(hard_split_span(text, s, e, target_tokens))
        else:
            spans.append((s, e))

    chunks: list[Chunk] = []
    group: list[tuple[int, int]] = []
    group_tokens = 0

    def flush() -> None:
        nonlocal group, group_tokens
        if not group:
            return
        cs, ce = group[0][0], group[-1][1]
        chunk_text = text[cs:ce]
        chunks.append(
            Chunk(
                text=chunk_text,
                chunk_index=0,
                heading=section.heading,
                page=section.page,
                start_offset=base + cs,
                end_offset=base + ce,
                token_count=estimate_tokens(chunk_text),
            )
        )
        group = []
        group_tokens = 0

    for span in spans:
        span_tokens = estimate_tokens(text[span[0] : span[1]])
        if group and group_tokens + span_tokens > target_tokens:
            flush()
        group.append(span)
        group_tokens += span_tokens
    flush()
    return chunks


class SentenceChunker:
    """Default strategy: whole-sentence packing up to target_tokens."""

    name = "sentence"

    def __init__(self, target_tokens: int = 800):
        self.target_tokens = target_tokens

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section, sec_base in iter_sections_with_base(doc):
            chunks.extend(pack_sentences(section, sec_base, self.target_tokens))
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return chunks
