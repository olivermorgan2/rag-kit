"""LLM chat providers (PRD FR-7) and the settings-driven factory.

Mirrors ``rag_kit.embeddings``: a ``ChatProvider`` protocol lives in
``base.py``, with concrete ``OpenAICompatibleChat`` and ``FakeChat``
implementations for production and tests respectively.
"""

from __future__ import annotations

from rag_kit.llm.base import ChatError, ChatProvider, ChatResponse
from rag_kit.llm.fake import FakeChat
from rag_kit.llm.openai_compatible import OpenAICompatibleChat

__all__ = [
    "ChatError",
    "ChatProvider",
    "ChatResponse",
    "FakeChat",
    "OpenAICompatibleChat",
]
