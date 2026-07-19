"""HTTP chat client for any OpenAI-compatible /chat/completions endpoint.

Mirrors ``rag_kit.embeddings.openai_compatible`` for the retry/backoff
shape: ``MAX_ATTEMPTS = 5`` attempts, exponential backoff
``0.5 * 2**attempt``, retry on HTTP 429/5xx and transport errors honoring
``Retry-After`` when present, and raise :class:`ChatError` on exhaustion
or a non-retryable status. Non-streaming for now (a later task adds SSE
streaming support).
"""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

from rag_kit.llm.base import ChatError, ChatResponse

MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 0.5


class OpenAICompatibleChat:
    """Chat provider speaking the OpenAI ``POST {base_url}/chat/completions`` protocol."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float = 60,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """``transport`` / ``client`` exist so tests can inject httpx.MockTransport."""
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._sleep = sleep
        if client is not None:
            self._client = client
        else:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    # -- ChatProvider protocol -----------------------------------------------------

    def complete(
        self, messages: list[dict], *, stream: bool = False
    ) -> ChatResponse:
        if stream:
            raise NotImplementedError(
                "Streaming chat responses are not implemented yet; a later task adds SSE."
            )
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {"model": self._model, "messages": messages, "stream": False}
        last_error = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            retry_after: float | None = None
            try:
                response = self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"transport error: {exc!r}"
            else:
                if response.status_code == 200:
                    return self._parse_response(response)
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                else:
                    raise ChatError(
                        f"chat request to {url} failed with non-retryable "
                        f"HTTP {response.status_code}: {response.text[:200]}"
                    )
            if attempt < MAX_ATTEMPTS - 1:
                delay = retry_after if retry_after is not None else _backoff_delay(attempt)
                self._sleep(delay)
        raise ChatError(
            f"chat request to {url} (model {self._model!r}) failed after "
            f"{MAX_ATTEMPTS} attempts; last error: {last_error}"
        )

    # -- internals -----------------------------------------------------------------

    def _parse_response(self, response: httpx.Response) -> ChatResponse:
        try:
            body: Any = response.json()
            content = body["choices"][0]["message"]["content"]
            usage = body["usage"]
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage["completion_tokens"])
            model = str(body.get("model", self._model))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ChatError(
                f"could not parse chat response from {response.request.url}: {exc!r}"
            ) from exc
        if content is None:
            # OpenAI allows null content (e.g. tool-call-only responses); treat
            # that as malformed for the non-tool-calling v1 surface.
            raise ChatError(
                f"chat response from {response.request.url} had no message content"
            )
        return ChatResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
        )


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
