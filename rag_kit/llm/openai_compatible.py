"""HTTP chat client for any OpenAI-compatible /chat/completions endpoint.

Mirrors ``rag_kit.embeddings.openai_compatible`` for the retry/backoff
shape: ``MAX_ATTEMPTS = 5`` attempts, exponential backoff
``0.5 * 2**attempt``, retry on HTTP 429/5xx and transport errors honoring
``Retry-After`` when present, and raise :class:`ChatError` on exhaustion
or a non-retryable status.

Non-streaming returns a :class:`ChatResponse`. Streaming (``stream=True``)
returns a generator that yields ``{"delta": "..."}`` for each text chunk
followed by exactly one ``{"final": True, "content": ..., "prompt_tokens":
..., "completion_tokens": ..., "model": ...}`` event. The retry logic only
applies to the *initial* request that opens the stream; a mid-stream
transport error raises :class:`ChatError` immediately (partial output
cannot be safely replayed).
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterator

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
    ) -> ChatResponse | Iterator[dict]:
        if stream:
            return self._complete_stream(messages)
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

    def _complete_stream(self, messages: list[dict]) -> Iterator[dict]:
        """Generator: yields deltas then one final event with usage + full text."""
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        # Open the stream with the same retry policy as the non-streaming path.
        # A failure before any bytes arrive is retryable; once streaming has
        # started, a transport error is terminal (partial output can't be
        # safely replayed).
        ctx: Any = None
        response: httpx.Response | None = None
        last_error = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            retry_after: float | None = None
            ctx = self._client.stream("POST", url, json=payload)
            try:
                response = ctx.__enter__()
            except httpx.HTTPError as exc:
                last_error = f"transport error: {exc!r}"
                ctx = None
                response = None
            else:
                if response.status_code == 200:
                    break  # success — stream is open
                if response.status_code == 429 or response.status_code >= 500:
                    # Read the error body for diagnostics before closing.
                    try:
                        response.read()
                    except httpx.HTTPError:
                        pass
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    ctx.__exit__(None, None, None)
                    ctx = None
                    response = None
                else:
                    status_code = response.status_code
                    try:
                        response.read()
                    except httpx.HTTPError:
                        pass
                    body = response.text[:200]
                    ctx.__exit__(None, None, None)
                    ctx = None
                    response = None
                    raise ChatError(
                        f"chat request to {url} failed with non-retryable "
                        f"HTTP {status_code}: {body}"
                    )
            if attempt < MAX_ATTEMPTS - 1 and ctx is None:
                delay = retry_after if retry_after is not None else _backoff_delay(attempt)
                self._sleep(delay)
        else:
            raise ChatError(
                f"chat request to {url} (model {self._model!r}) failed after "
                f"{MAX_ATTEMPTS} attempts; last error: {last_error}"
            )

        # Stream is open — iterate SSE lines. A mid-stream transport error is
        # terminal (no retry): partial output can't be safely replayed, and a
        # reconnect would re-emit content the caller already saw. GeneratorExit
        # (client disconnect) also lands on the yield below; the finally closes
        # the httpx stream context so the connection is not leaked.
        assert response is not None
        full_text = ""
        last_usage: dict | None = None
        try:
            for line in response.iter_lines():
                if not line:
                    # Keep-alive blank line — skip.
                    continue
                if line == "data: [DONE]":
                    break
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :]
                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    # Malformed JSON payload — skip the chunk rather than fail
                    # the whole stream for one bad line.
                    continue
                if not isinstance(chunk, dict):
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    last_usage = usage
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        full_text += content
                        yield {"delta": content}
        except httpx.HTTPError as exc:
            raise ChatError(f"mid-stream transport error: {exc!r}") from exc
        finally:
            ctx.__exit__(None, None, None)

        if last_usage is not None:
            try:
                prompt_tokens = int(last_usage.get("prompt_tokens", 0))
            except (TypeError, ValueError):
                prompt_tokens = 0
            try:
                completion_tokens = int(last_usage.get("completion_tokens", 0))
            except (TypeError, ValueError):
                completion_tokens = 0
        else:
            # No usage chunk — estimate from the accumulated text.
            prompt_tokens = 0
            completion_tokens = len(full_text.split())

        yield {
            "final": True,
            "content": full_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": self._model,
        }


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
