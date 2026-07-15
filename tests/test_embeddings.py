"""Tests for rag_kit.embeddings: fake provider, OpenAI-compatible client, factory."""

from __future__ import annotations

import importlib.util
import json
import math

import httpx
import pytest

from rag_kit.config import Settings
from rag_kit.embeddings import (
    EmbeddingError,
    FakeEmbeddings,
    OpenAICompatibleEmbeddings,
    get_provider,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------------
# FakeEmbeddings
# ---------------------------------------------------------------------------------


class TestFakeEmbeddings:
    def test_deterministic_across_instances(self):
        text = "The quick brown fox jumps over the lazy dog"
        first = FakeEmbeddings().embed_query(text)
        second = FakeEmbeddings().embed_query(text)
        assert first == second

    def test_default_dimension_and_unit_norm(self):
        provider = FakeEmbeddings()
        assert provider.dimension() == 32
        vector = provider.embed_query("some words here")
        assert len(vector) == 32
        assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)

    def test_word_overlap_more_similar_than_unrelated(self):
        provider = FakeEmbeddings()
        a = provider.embed_query("chroma vector database persistence layer")
        b = provider.embed_query("the chroma vector database stores embeddings")
        c = provider.embed_query("banana pancakes with maple syrup breakfast")
        assert cosine(a, b) > cosine(a, c)

    def test_embed_texts_matches_embed_query(self):
        provider = FakeEmbeddings()
        texts = ["alpha beta", "gamma delta"]
        assert provider.embed_texts(texts) == [provider.embed_query(t) for t in texts]

    def test_wordless_text_is_stable_unit_vector(self):
        provider = FakeEmbeddings()
        v1 = provider.embed_query("!!! ???")
        v2 = provider.embed_query("!!! ???")
        assert v1 == v2
        assert math.isclose(math.sqrt(sum(v * v for v in v1)), 1.0, rel_tol=1e-9)

    def test_protocol_metadata(self):
        provider = FakeEmbeddings(dimension=8)
        assert provider.provider_name() == "fake"
        assert provider.dimension() == 8
        assert "fake" in provider.model_name()


# ---------------------------------------------------------------------------------
# OpenAICompatibleEmbeddings (httpx.MockTransport)
# ---------------------------------------------------------------------------------


BASE_URL = "https://mock.example/v1"


def ok_response(request: httpx.Request) -> httpx.Response:
    inputs = json.loads(request.content)["input"]
    data = [
        {"index": i, "embedding": [float(i), float(len(text))]}
        for i, text in enumerate(inputs)
    ]
    return httpx.Response(200, json={"data": data})


def make_provider(handler, batch_size: int = 64, api_key: str = "test-key"):
    sleeps: list[float] = []
    provider = OpenAICompatibleEmbeddings(
        base_url=BASE_URL,
        model="test/model",
        api_key=api_key,
        batch_size=batch_size,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    return provider, sleeps


class TestOpenAICompatibleEmbeddings:
    def test_batching_splits_requests_by_batch_size(self):
        seen_inputs: list[list[str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            assert payload["model"] == "test/model"
            assert request.url == f"{BASE_URL}/embeddings"
            assert request.headers["Authorization"] == "Bearer test-key"
            seen_inputs.append(payload["input"])
            return ok_response(request)

        provider, _ = make_provider(handler, batch_size=2)
        texts = ["a", "bb", "ccc", "dddd", "eeeee"]
        vectors = provider.embed_texts(texts)

        assert seen_inputs == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
        assert len(vectors) == 5
        # Second component of each vector encodes the text length: order preserved.
        assert [v[1] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_response_vectors_reordered_by_index(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [1.0]},
                        {"index": 0, "embedding": [0.0]},
                    ]
                },
            )

        provider, _ = make_provider(handler)
        assert provider.embed_texts(["x", "y"]) == [[0.0], [1.0]]

    def test_retry_then_success_respects_retry_after(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "3"})
            if calls["n"] == 2:
                return httpx.Response(503)
            return ok_response(request)

        provider, sleeps = make_provider(handler)
        vector = provider.embed_query("hello")

        assert calls["n"] == 3
        assert vector == [0.0, 5.0]
        assert sleeps[0] == 3.0  # Retry-After honored
        assert sleeps[1] == 1.0  # exponential backoff: 0.5 * 2**1

    def test_error_after_max_retries(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(500, text="boom")

        provider, sleeps = make_provider(handler)
        with pytest.raises(EmbeddingError, match="failed after 5 attempts"):
            provider.embed_texts(["hello"])
        assert calls["n"] == 5
        assert len(sleeps) == 4  # no sleep after the final attempt

    def test_transport_errors_are_retried(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                raise httpx.ConnectError("connection refused")
            return ok_response(request)

        provider, _ = make_provider(handler)
        assert provider.embed_query("hi") == [0.0, 2.0]
        assert calls["n"] == 3

    def test_non_retryable_status_fails_immediately(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, text="bad key")

        provider, sleeps = make_provider(handler)
        with pytest.raises(EmbeddingError, match="non-retryable"):
            provider.embed_query("hi")
        assert calls["n"] == 1
        assert sleeps == []

    def test_dimension_lazy_from_first_response_and_cached(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return ok_response(request)

        provider, _ = make_provider(handler)
        assert provider.dimension() == 2  # triggers one probe request
        assert calls["n"] == 1
        assert provider.dimension() == 2  # cached: no further requests
        assert calls["n"] == 1

    def test_protocol_metadata(self):
        provider, _ = make_provider(ok_response)
        assert provider.provider_name() == "openai_compatible"
        assert provider.model_name() == "test/model"


# ---------------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------------


@pytest.fixture
def no_env_keys(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("RAGKIT_API_KEY", raising=False)


class TestGetProvider:
    def test_fake(self, no_env_keys):
        provider = get_provider(Settings(embedding_provider="fake"))
        assert isinstance(provider, FakeEmbeddings)

    def test_openai_compatible_with_key(self, no_env_keys):
        settings = Settings(embedding_provider="openai_compatible", api_key="sk-test")
        provider = get_provider(settings)
        assert isinstance(provider, OpenAICompatibleEmbeddings)
        assert provider.model_name() == settings.embedding_model

    def test_openai_compatible_key_from_openrouter_env(self, no_env_keys, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-env")
        settings = Settings(embedding_provider="openai_compatible", api_key="")
        assert isinstance(get_provider(settings), OpenAICompatibleEmbeddings)

    def test_openai_compatible_missing_key_raises(self, no_env_keys):
        settings = Settings(embedding_provider="openai_compatible", api_key="")
        with pytest.raises(ValueError, match="API key"):
            get_provider(settings)

    def test_unknown_provider_raises(self, no_env_keys):
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            get_provider(Settings(embedding_provider="does-not-exist"))


# ---------------------------------------------------------------------------------
# Local provider: only the helpful-ImportError path (heavy optional dependency)
# ---------------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is not None,
    reason="sentence-transformers is installed; the ImportError path is unreachable",
)
def test_local_provider_missing_dependency_message():
    from rag_kit.embeddings.local import LocalSentenceTransformers

    with pytest.raises(ImportError, match="uv sync --extra local"):
        LocalSentenceTransformers()
