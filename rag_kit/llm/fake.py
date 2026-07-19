"""Deterministic fake chat provider for tests and CI (no API, no model).

A :class:`FakeChat` is constructed with a queue of scripted answers; each
call to :meth:`complete` pops the next one and returns it. Token counts
are simple deterministic word-counts of the input/output — exact values do
not matter, but determinism does, so tests get fully reproducible behavior.
"""

from __future__ import annotations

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
    ) -> ChatResponse:
        if stream:
            raise NotImplementedError("FakeChat does not implement streaming.")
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
