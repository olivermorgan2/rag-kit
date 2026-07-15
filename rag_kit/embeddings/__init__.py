"""Embedding providers (PRD FR-5) and the settings-driven factory."""

from __future__ import annotations

from rag_kit.config import Settings
from rag_kit.embeddings.base import EmbeddingProvider
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.embeddings.openai_compatible import EmbeddingError, OpenAICompatibleEmbeddings

__all__ = [
    "EmbeddingError",
    "EmbeddingProvider",
    "FakeEmbeddings",
    "OpenAICompatibleEmbeddings",
    "get_provider",
]


def get_provider(settings: Settings) -> EmbeddingProvider:
    """Build the embedding provider named by ``settings.embedding_provider``."""
    provider = settings.embedding_provider
    if provider == "openai_compatible":
        api_key = settings.resolve_api_key()
        if not api_key:
            raise ValueError(
                "The 'openai_compatible' embedding provider needs an API key, but none is "
                "configured. Set the RAGKIT_API_KEY or OPENROUTER_API_KEY environment "
                "variable (see .env.example)."
            )
        return OpenAICompatibleEmbeddings(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            api_key=api_key,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "local":
        # Imported lazily so the optional sentence-transformers extra is only
        # touched when the local provider is actually selected.
        from rag_kit.embeddings.local import LocalSentenceTransformers

        return LocalSentenceTransformers()
    if provider == "fake":
        return FakeEmbeddings()
    raise ValueError(
        f"Unknown embedding provider {provider!r}; "
        "expected 'openai_compatible', 'local', or 'fake'."
    )
