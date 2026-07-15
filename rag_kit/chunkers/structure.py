"""Structure chunker (PRD FR-4).

Splits along document structure — one chunk per Section (Markdown/DOCX heading
or PDF page boundary). Sections whose text exceeds the target size fall back to
sentence packing within the section, so every emitted chunk still carries its
section's heading and page.
"""

from __future__ import annotations

from rag_kit.chunkers.sentence import iter_sections_with_base, pack_sentences
from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ParsedDocument


class StructureChunker:
    """One chunk per section, with sentence-packing fallback for oversized sections."""

    name = "structure"

    def __init__(self, target_tokens: int = 800):
        self.target_tokens = target_tokens

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section, base in iter_sections_with_base(doc):
            text = section.text
            if estimate_tokens(text) > self.target_tokens:
                chunks.extend(pack_sentences(section, base, self.target_tokens))
                continue
            start, end = 0, len(text)
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            chunk_text = text[start:end]
            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=0,
                    heading=section.heading,
                    page=section.page,
                    start_offset=base + start,
                    end_offset=base + end,
                    token_count=estimate_tokens(chunk_text),
                )
            )
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return chunks
