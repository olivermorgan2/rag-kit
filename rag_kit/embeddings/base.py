"""Embedding provider protocol (PRD FR-5)."""

from __future__ import annotations

from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def provider_name(self) -> str: ...

    def model_name(self) -> str: ...

    def dimension(self) -> int: ...
