"""Token chunker (PRD FR-4).

Fixed-size sliding window of approximately target_tokens with configurable
overlap (default 0 — per arXiv:2601.14123, overlap adds indexing cost with no
quality benefit). Token counts are approximated via estimate_tokens over words,
so windows always break at word boundaries. Windows do not cross section
boundaries so each chunk keeps an unambiguous heading/page.
"""

from __future__ import annotations

import re

from rag_kit.chunkers.sentence import iter_sections_with_base
from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ParsedDocument, Section

_WORD = re.compile(r"\S+")


class TokenChunker:
    """Sliding window of target_tokens with overlap_tokens of lookback."""

    name = "token"

    def __init__(self, target_tokens: int = 800, overlap_tokens: int = 0):
        if overlap_tokens < 0:
            raise ValueError("overlap_tokens must be >= 0")
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section, base in iter_sections_with_base(doc):
            chunks.extend(self._window_section(section, base))
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return chunks

    def _window_section(self, section: Section, base: int) -> list[Chunk]:
        text = section.text
        # (start, end, token estimate) per word.
        words = [(m.start(), m.end(), estimate_tokens(m.group())) for m in _WORD.finditer(text)]
        if not words:
            return []

        chunks: list[Chunk] = []
        n = len(words)
        i = 0
        while i < n:
            j = i
            tokens = 0
            while j < n and (j == i or tokens + words[j][2] <= self.target_tokens):
                tokens += words[j][2]
                j += 1
            cs, ce = words[i][0], words[j - 1][1]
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
            if j >= n:
                break
            if self.overlap_tokens > 0:
                # Walk back from the window end until we have >= overlap_tokens,
                # but always advance past the previous window start.
                k = j
                back = 0
                while k > i + 1 and back < self.overlap_tokens:
                    k -= 1
                    back += words[k][2]
                i = k
            else:
                i = j
        return chunks
