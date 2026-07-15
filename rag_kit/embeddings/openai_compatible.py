"""HTTP client for any OpenAI-compatible /embeddings endpoint (PRD FR-5).

Default target is OpenRouter; pointing ``base_url`` at OpenAI or another
compatible endpoint requires only config changes. Requests are batched and
retried with exponential backoff on rate limits, server errors, and transport
failures.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 0.5


class EmbeddingError(RuntimeError):
    """Raised when the embedding provider fails permanently."""


class OpenAICompatibleEmbeddings:
    """Embedding provider speaking the OpenAI ``POST {base_url}/embeddings`` protocol."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        batch_size: int = 64,
        timeout: float = 60,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """``transport`` / ``client`` exist so tests can inject httpx.MockTransport."""
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._batch_size = max(1, batch_size)
        self._sleep = sleep
        self._dimension: int | None = None
        if client is not None:
            self._client = client
        else:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    # -- EmbeddingProvider protocol -------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._post_batch(texts[start : start + self._batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._post_batch([text])[0]

    def provider_name(self) -> str:
        return "openai_compatible"

    def model_name(self) -> str:
        return self._model

    def dimension(self) -> int:
        """Vector dimension, lazily determined from the first API response and cached."""
        if self._dimension is None:
            self.embed_query("dimension probe")
        assert self._dimension is not None  # set by the successful request above
        return self._dimension

    # -- internals -------------------------------------------------------------------

    def _post_batch(self, texts: list[str]) -> list[list[float]]:
        url = f"{self._base_url}/embeddings"
        payload = {"model": self._model, "input": texts}
        last_error = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            retry_after: float | None = None
            try:
                response = self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"transport error: {exc!r}"
            else:
                if response.status_code == 200:
                    return self._parse_response(response, expected=len(texts))
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                else:
                    raise EmbeddingError(
                        f"embedding request to {url} failed with non-retryable "
                        f"HTTP {response.status_code}: {response.text[:200]}"
                    )
            if attempt < MAX_ATTEMPTS - 1:
                delay = retry_after if retry_after is not None else _backoff_delay(attempt)
                self._sleep(delay)
        raise EmbeddingError(
            f"embedding request to {url} (model {self._model!r}) failed after "
            f"{MAX_ATTEMPTS} attempts; last error: {last_error}"
        )

    def _parse_response(self, response: httpx.Response, expected: int) -> list[list[float]]:
        try:
            body: Any = response.json()
            data = sorted(body["data"], key=lambda item: item.get("index", 0))
            vectors = [item["embedding"] for item in data]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(
                f"could not parse embeddings response from {response.request.url}: {exc!r}"
            ) from exc
        if len(vectors) != expected:
            raise EmbeddingError(
                f"embeddings response from {response.request.url} returned "
                f"{len(vectors)} vectors for {expected} inputs"
            )
        if self._dimension is None and vectors:
            self._dimension = len(vectors[0])
        return vectors


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff: 0.5s, 1s, 2s, 4s for attempts 0..3."""
    return BACKOFF_BASE_SECONDS * (2**attempt)


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header given in seconds; ignore HTTP-date forms."""
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
