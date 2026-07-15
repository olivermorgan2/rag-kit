"""Tests for rag_kit.chunkers: sentence, token, semantic, structure + factory."""

from __future__ import annotations

import pytest

from rag_kit.chunkers import (
    SemanticChunker,
    SentenceChunker,
    StructureChunker,
    TokenChunker,
    fingerprint_for,
    get_chunker,
)
from rag_kit.chunkers.sentence import sentence_spans
from rag_kit.tokens import estimate_tokens
from rag_kit.types import ParsedDocument, Section


class StubEmbedder:
    """Deterministic EmbeddingProvider: vector chosen by keyword contained in the text."""

    def __init__(self, keyword_vectors: dict[str, list[float]], default=(1.0, 0.0, 0.0)):
        self.keyword_vectors = keyword_vectors
        self.default = list(default)
        self.embed_texts_calls = 0

    def _vector(self, text: str) -> list[float]:
        for keyword, vector in self.keyword_vectors.items():
            if keyword in text:
                return list(vector)
        return list(self.default)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_texts_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def provider_name(self) -> str:
        return "stub"

    def model_name(self) -> str:
        return "stub-model"

    def dimension(self) -> int:
        return 3


def doc_of(*sections: Section) -> ParsedDocument:
    return ParsedDocument(title="Test Doc", sections=list(sections))


# ---------------------------------------------------------------- sentence


class TestSentenceChunker:
    def test_name_and_default(self):
        assert SentenceChunker.name == "sentence"
        assert SentenceChunker().target_tokens == 800

    def test_small_doc_single_chunk(self):
        doc = doc_of(Section(text="One sentence. Another sentence here!"))
        chunks = SentenceChunker(target_tokens=800).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "One sentence. Another sentence here!"
        assert chunks[0].chunk_index == 0
        assert chunks[0].token_count == estimate_tokens(chunks[0].text)

    def test_packs_up_to_target_without_mid_sentence_splits(self):
        sentences = [f"Sentence number {i} contains a few extra words for padding." for i in range(10)]
        text = " ".join(sentences)
        doc = doc_of(Section(text=text))
        target = 30
        chunks = SentenceChunker(target_tokens=target).chunk(doc)
        assert len(chunks) > 1
        # Every chunk boundary falls on a sentence boundary.
        for chunk in chunks:
            assert chunk.text.endswith(".")
            assert chunk.text.startswith("Sentence")
        # All sentences preserved, in order.
        assert " ".join(c.text for c in chunks) == text
        # Each chunk holds whole sentences and respects the target.
        for chunk in chunks:
            assert chunk.token_count <= target + 1

    def test_abbreviations_not_split(self):
        text = "Dr. Smith met Mr. Jones, e.g. at the lab. They talked."
        spans = sentence_spans(text)
        assert [text[s:e] for s, e in spans] == [
            "Dr. Smith met Mr. Jones, e.g. at the lab.",
            "They talked.",
        ]

    def test_oversized_single_sentence_hard_split(self):
        long_sentence = "word " * 400 + "end."  # ~500 tokens as one sentence
        doc = doc_of(Section(text=long_sentence))
        chunks = SentenceChunker(target_tokens=50).chunk(doc)
        assert len(chunks) > 1
        for chunk in chunks:
            # Packing sums per-word estimates; each "word" is 1 token, so <= 50 words.
            assert len(chunk.text.split()) <= 50
            # Whole-slice estimate includes spaces, so allow the heuristic's drift.
            assert chunk.token_count <= 65
            assert not chunk.text.startswith(" ")

    def test_heading_page_and_offsets(self):
        sec1 = Section(text="First section sentence.", heading="Intro", page=1)
        sec2 = Section(text="Second section sentence.", heading="Body", page=2)
        doc = doc_of(sec1, sec2)
        chunks = SentenceChunker(target_tokens=800).chunk(doc)
        assert len(chunks) == 2
        assert [c.chunk_index for c in chunks] == [0, 1]
        assert chunks[0].heading == "Intro" and chunks[0].page == 1
        assert chunks[1].heading == "Body" and chunks[1].page == 2
        # Offsets index into the concatenated section texts (full_text layout).
        full = doc.full_text
        for chunk in chunks:
            assert full[chunk.start_offset : chunk.end_offset] == chunk.text

    def test_empty_sections_skipped(self):
        doc = doc_of(Section(text="   "), Section(text="Real content here."), Section(text=""))
        chunks = SentenceChunker(target_tokens=800).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "Real content here."

    def test_empty_document(self):
        assert SentenceChunker().chunk(doc_of()) == []


# ---------------------------------------------------------------- token


class TestTokenChunker:
    def test_name(self):
        assert TokenChunker.name == "token"

    def test_no_overlap_partitions_words(self):
        # 12 three-letter words: each estimates to exactly 1 token.
        words = [f"w{i:02d}" for i in range(12)]
        doc = doc_of(Section(text=" ".join(words)))
        chunks = TokenChunker(target_tokens=4, overlap_tokens=0).chunk(doc)
        assert [c.text.split() for c in chunks] == [words[0:4], words[4:8], words[8:12]]
        assert [c.chunk_index for c in chunks] == [0, 1, 2]

    def test_overlap_repeats_tail_words(self):
        words = [f"w{i:02d}" for i in range(10)]
        doc = doc_of(Section(text=" ".join(words)))
        chunks = TokenChunker(target_tokens=4, overlap_tokens=2).chunk(doc)
        # Windows advance by target - overlap = 2 words.
        assert chunks[0].text.split() == words[0:4]
        assert chunks[1].text.split() == words[2:6]
        # Every consecutive pair shares the 2-word overlap.
        for a, b in zip(chunks, chunks[1:]):
            assert a.text.split()[-2:] == b.text.split()[:2]
        # Last chunk reaches the end of the text.
        assert chunks[-1].text.split()[-1] == words[-1]

    def test_offsets_and_token_count(self):
        text = "alpha beta gamma delta epsilon zeta"
        doc = doc_of(Section(text=text, heading="H", page=3))
        chunks = TokenChunker(target_tokens=3, overlap_tokens=0).chunk(doc)
        for chunk in chunks:
            assert text[chunk.start_offset : chunk.end_offset] == chunk.text
            assert chunk.token_count == estimate_tokens(chunk.text)
            assert chunk.heading == "H" and chunk.page == 3

    def test_invalid_overlap_rejected(self):
        with pytest.raises(ValueError):
            TokenChunker(target_tokens=10, overlap_tokens=10)
        with pytest.raises(ValueError):
            TokenChunker(target_tokens=10, overlap_tokens=-1)


# ---------------------------------------------------------------- semantic


class TestSemanticChunker:
    def test_name(self):
        assert SemanticChunker.name == "semantic"

    def test_merges_similar_adjacent_sentences(self):
        embedder = StubEmbedder(
            {
                "cats": [1.0, 0.0, 0.0],
                "kittens": [0.9, 0.1, 0.0],  # cos vs cats ~0.99 > 0.5
                "finance": [0.0, 1.0, 0.0],  # orthogonal to both
            }
        )
        doc = doc_of(
            Section(text="I like cats. Small kittens are lovely. The finance report is due.")
        )
        chunks = SemanticChunker(embedder, target_tokens=800).chunk(doc)
        assert len(chunks) == 2
        assert chunks[0].text == "I like cats. Small kittens are lovely."
        assert chunks[1].text == "The finance report is due."
        assert [c.chunk_index for c in chunks] == [0, 1]

    def test_dissimilar_sentences_not_merged(self):
        embedder = StubEmbedder(
            {"cats": [1.0, 0.0, 0.0], "finance": [0.0, 1.0, 0.0], "moon": [0.0, 0.0, 1.0]}
        )
        doc = doc_of(Section(text="I like cats. The finance report is due. The moon is bright."))
        chunks = SemanticChunker(embedder, target_tokens=800).chunk(doc)
        assert [c.text for c in chunks] == [
            "I like cats.",
            "The finance report is due.",
            "The moon is bright.",
        ]

    def test_target_size_caps_merging(self):
        # All sentences identical vectors (similar), but a tiny target stops merging.
        embedder = StubEmbedder({}, default=(1.0, 0.0, 0.0))
        text = "Cats sleep a lot every single day. Cats also purr quite loudly at night."
        doc = doc_of(Section(text=text))
        chunks = SemanticChunker(embedder, target_tokens=10).chunk(doc)
        assert len(chunks) == 2

    def test_batches_one_embed_call_per_document(self):
        embedder = StubEmbedder({})
        doc = doc_of(
            Section(text="One sentence here. Two sentences here.", heading="A"),
            Section(text="Three sentences here.", heading="B"),
        )
        SemanticChunker(embedder, target_tokens=800).chunk(doc)
        assert embedder.embed_texts_calls == 1

    def test_heading_and_offsets(self):
        embedder = StubEmbedder({})
        doc = doc_of(
            Section(text="Alpha sentence one. Alpha sentence two.", heading="A", page=1),
            Section(text="Beta sentence one.", heading="B", page=2),
        )
        chunks = SemanticChunker(embedder, target_tokens=800).chunk(doc)
        full = doc.full_text
        for chunk in chunks:
            assert full[chunk.start_offset : chunk.end_offset] == chunk.text
        assert {c.heading for c in chunks} == {"A", "B"}

    def test_empty_document_no_embed_call(self):
        embedder = StubEmbedder({})
        assert SemanticChunker(embedder).chunk(doc_of(Section(text="  "))) == []
        assert embedder.embed_texts_calls == 0


# ---------------------------------------------------------------- structure


class TestStructureChunker:
    def test_name(self):
        assert StructureChunker.name == "structure"

    def test_one_chunk_per_section(self):
        doc = doc_of(
            Section(text="Intro text here.", heading="Intro", page=1),
            Section(text="Body text here.", heading="Body", page=2),
            Section(text="Conclusion text.", heading="End", page=3),
        )
        chunks = StructureChunker(target_tokens=800).chunk(doc)
        assert len(chunks) == 3
        assert [c.heading for c in chunks] == ["Intro", "Body", "End"]
        assert [c.page for c in chunks] == [1, 2, 3]
        assert [c.chunk_index for c in chunks] == [0, 1, 2]
        full = doc.full_text
        for chunk in chunks:
            assert full[chunk.start_offset : chunk.end_offset] == chunk.text

    def test_oversized_section_falls_back_to_sentence_packing(self):
        big = " ".join(f"Sentence number {i} with several padding words inside." for i in range(20))
        doc = doc_of(
            Section(text="Small section.", heading="Small"),
            Section(text=big, heading="Big"),
        )
        chunks = StructureChunker(target_tokens=40).chunk(doc)
        small = [c for c in chunks if c.heading == "Small"]
        big_chunks = [c for c in chunks if c.heading == "Big"]
        assert len(small) == 1
        assert len(big_chunks) > 1
        for chunk in big_chunks:
            assert chunk.text.endswith(".")  # sentence-aligned fallback
        assert " ".join(c.text for c in big_chunks) == big

    def test_token_count_set(self):
        doc = doc_of(Section(text="Some section content."))
        (chunk,) = StructureChunker().chunk(doc)
        assert chunk.token_count == estimate_tokens(chunk.text)


# ---------------------------------------------------------------- factory


class TestFactory:
    def test_builds_each_strategy(self):
        assert isinstance(get_chunker("sentence", 800), SentenceChunker)
        assert isinstance(get_chunker("token", 800, overlap_tokens=50), TokenChunker)
        assert isinstance(get_chunker("structure", 800), StructureChunker)
        semantic = get_chunker("semantic", 800, embedder=StubEmbedder({}))
        assert isinstance(semantic, SemanticChunker)

    def test_params_wired_through(self):
        token_chunker = get_chunker("token", 123, overlap_tokens=45)
        assert token_chunker.target_tokens == 123
        assert token_chunker.overlap_tokens == 45

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            get_chunker("recursive", 800)

    def test_semantic_without_embedder_raises(self):
        with pytest.raises(ValueError):
            get_chunker("semantic", 800)

    def test_fingerprint_for(self):
        fp = fingerprint_for("sentence", 800)
        assert fp == "sentence(overlap_tokens=0,target_tokens=800)"
        assert fingerprint_for("sentence", 800) == fp  # stable
        assert fingerprint_for("sentence", 400) != fp
        assert fingerprint_for("token", 800, overlap_tokens=100) != fp
