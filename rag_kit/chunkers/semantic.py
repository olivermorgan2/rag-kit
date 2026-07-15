"""Semantic chunker (PRD FR-4).

Sentence-preserving: splits each section into sentences, embeds them via the
collection's EmbeddingProvider, and merges adjacent sentences while the cosine
similarity of adjacent sentence embeddings exceeds the threshold (0.5) and the
chunk stays under the target size. This is the only strategy that calls the
embedding provider at chunking time; all sentences of a document are embedded
in a single embed_texts batch.
"""

from __future__ import annotations

import math

from rag_kit.chunkers.sentence import (
    hard_split_span,
    iter_sections_with_base,
    sentence_spans,
)
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.tokens import estimate_tokens
from rag_kit.types import Chunk, ParsedDocument, Section


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticChunker:
    """Merge adjacent sentences with cosine similarity > threshold, up to target size."""

    name = "semantic"

    def __init__(
        self,
        embedder: EmbeddingProvider,
        target_tokens: int = 800,
        similarity_threshold: float = 0.5,
    ):
        self.embedder = embedder
        self.target_tokens = target_tokens
        self.similarity_threshold = similarity_threshold

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        per_section: list[tuple[Section, int, list[tuple[int, int]]]] = []
        all_sentences: list[str] = []
        for section, base in iter_sections_with_base(doc):
            spans = sentence_spans(section.text)
            if not spans:
                continue
            per_section.append((section, base, spans))
            all_sentences.extend(section.text[s:e] for s, e in spans)
        if not all_sentences:
            return []

        embeddings = self.embedder.embed_texts(all_sentences)

        chunks: list[Chunk] = []
        cursor = 0
        for section, base, spans in per_section:
            section_embeddings = embeddings[cursor : cursor + len(spans)]
            cursor += len(spans)
            chunks.extend(self._merge_section(section, base, spans, section_embeddings))
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return chunks

    def _merge_section(
        self,
        section: Section,
        base: int,
        spans: list[tuple[int, int]],
        embeddings: list[list[float]],
    ) -> list[Chunk]:
        text = section.text
        chunks: list[Chunk] = []

        def emit(group: list[int]) -> None:
            cs, ce = spans[group[0]][0], spans[group[-1]][1]
            if len(group) == 1 and estimate_tokens(text[cs:ce]) > self.target_tokens:
                pieces = hard_split_span(text, cs, ce, self.target_tokens)
            else:
                pieces = [(cs, ce)]
            for ps, pe in pieces:
                piece_text = text[ps:pe]
                chunks.append(
                    Chunk(
                        text=piece_text,
                        chunk_index=0,
                        heading=section.heading,
                        page=section.page,
                        start_offset=base + ps,
                        end_offset=base + pe,
                        token_count=estimate_tokens(piece_text),
                    )
                )

        group = [0]
        group_tokens = estimate_tokens(text[spans[0][0] : spans[0][1]])
        for idx in range(1, len(spans)):
            sent_tokens = estimate_tokens(text[spans[idx][0] : spans[idx][1]])
            similar = _cosine(embeddings[idx - 1], embeddings[idx]) > self.similarity_threshold
            if similar and group_tokens + sent_tokens <= self.target_tokens:
                group.append(idx)
                group_tokens += sent_tokens
            else:
                emit(group)
                group = [idx]
                group_tokens = sent_tokens
        emit(group)
        return chunks
