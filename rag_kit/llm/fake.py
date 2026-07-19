"""Deterministic fake chat provider for tests and CI (no API, no model).

A :class:`FakeChat` is constructed with a queue of scripted answers; each
call to :meth:`complete` pops the next one and returns it. Token counts
are simple deterministic word-counts of the input/output — exact values do
not matter, but determinism does, so tests get fully reproducible behavior.

Streaming (``stream=True``) returns a generator that splits the next
scripted response into words, yields ``{"delta": word + " "}`` for each,
then yields one ``{"final": True, ...}`` event with the full response,
token counts, and ``model``. ``ChatError`` is raised (lazily, on the first
iteration) if the scripted-response queue is exhausted — same as the non-
streaming path.
"""

from __future__ import annotations

from typing import Iterator

from rag_kit.llm.base import ChatError, ChatResponse


def _word_count(text: str) -> int:
    return len(text.split())


class FakeChat:
    """Scripted chat provider: pops responses from a queue in order."""

    def __init__(self, responses: list[str]) -> None:
        # Copy so the caller's list isn't mutated by `complete`.
        self._responses: list[str] = list(responses)
        self._model = "fake-chat"

    # -- ChatProvider protocol -----------------------------------------------------

    def complete(
        self, messages: list[dict], *, stream: bool = False
    ) -> ChatResponse | Iterator[dict]:
        if stream:
            return self._complete_stream(messages)
        if not self._responses:
            raise ChatError("FakeChat has no scripted response left for this call.")
        content = self._responses.pop(0)
        prompt_tokens = sum(
            _word_count(m.get("content", "")) for m in messages if isinstance(m, dict)
        )
        return ChatResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=_word_count(content),
            model=self._model,
        )

    def _complete_stream(self, messages: list[dict]) -> Iterator[dict]:
        # Raise lazily on the first iteration so the caller sees a generator
        # (matching the OpenAI-compatible provider) rather than an exception
        # at call time.
        if not self._responses:
            raise ChatError("FakeChat has no scripted response left for this call.")
        content = self._responses.pop(0)
        prompt_tokens = sum(
            _word_count(m.get("content", "")) for m in messages if isinstance(m, dict)
        )
        for word in content.split():
            yield {"delta": word + " "}
        yield {
            "final": True,
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": _word_count(content),
            "model": self._model,
        }
