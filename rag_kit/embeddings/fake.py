"""Deterministic fake embedding provider for tests and CI (no API, no model).

Vectors come from a bag-of-words hashing trick: each lowercased word is hashed
(sha256, stable across processes) into one of ``dimension`` buckets, bucket
counts are accumulated, and the result is L2-normalized. Texts that share words
therefore land closer in cosine space than unrelated texts, which makes golden
retrieval tests meaningful without a real embedding model.
"""

from __future__ import annotations

import hashlib
import math
import re

_WORD_RE = re.compile(r"[a-z0-9]+")


class FakeEmbeddings:
    def __init__(self, dimension: int = 32) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        self._dimension = dimension

    # -- EmbeddingProvider protocol -------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def provider_name(self) -> str:
        return "fake"

    def model_name(self) -> str:
        return f"fake-bow-{self._dimension}"

    def dimension(self) -> int:
        return self._dimension

    # -- internals -------------------------------------------------------------------

    def _bucket(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        words = _WORD_RE.findall(text.lower())
        if not words:
            # No words at all: fall back to a stable unit vector seeded by the raw text.
            vector[self._bucket(f"\x00raw:{text}")] = 1.0
            return vector
        for word in words:
            vector[self._bucket(word)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector]
