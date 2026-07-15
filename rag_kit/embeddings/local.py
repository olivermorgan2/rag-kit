"""Fully offline embedding provider via sentence-transformers (PRD FR-5).

sentence-transformers (and its torch dependency) is an optional extra; it is
imported lazily inside ``__init__`` so this module can always be imported.
"""

from __future__ import annotations


class LocalSentenceTransformers:
    """No-API-key embedding provider backed by a local sentence-transformers model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "The local embedding provider needs the optional 'sentence-transformers' "
                "dependency, which is not installed. Install it with: uv sync --extra local"
            ) from exc
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    # -- EmbeddingProvider protocol -------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def provider_name(self) -> str:
        return "local"

    def model_name(self) -> str:
        return self._model_name

    def dimension(self) -> int:
        return self._dimension
