"""Chat provider protocol (PRD FR-7 — LLM chat layer).

A ``ChatProvider`` turns an OpenAI chat-completions message list into a
``ChatResponse``. Implementations live alongside this module
(``openai_compatible``, ``fake``); later tasks add a streaming variant and
a settings-driven factory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class ChatResponse:
    """A single completed chat response from a provider.

    ``content`` is the assistant's text; ``prompt_tokens`` /
    ``completion_tokens`` are the provider-reported usage counts (or a
    deterministic stand-in for fake providers); ``model`` is the model
    name the provider echoed back (or the one the client was configured
    with for fakes).
    """

    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str


class ChatError(RuntimeError):
    """Raised when the chat provider fails permanently (retries exhausted
    or a non-retryable HTTP status / malformed response)."""


@runtime_checkable
class ChatProvider(Protocol):
    """Anything that can complete an OpenAI-shaped chat message list."""

    def complete(
        self, messages: list[dict], *, stream: bool = False
    ) -> ChatResponse: ...
