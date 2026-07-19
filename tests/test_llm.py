"""Tests for rag_kit.llm: FakeChat, OpenAICompatibleChat (via httpx.MockTransport)."""

from __future__ import annotations

import json

import httpx
import pytest

from rag_kit.llm import ChatError, ChatResponse, FakeChat, OpenAICompatibleChat

# ---------------------------------------------------------------------------------
# FakeChat
# ---------------------------------------------------------------------------------


class TestFakeChat:
    def test_scripted_responses_popped_in_order(self):
        chat = FakeChat(["first answer", "second answer"])
        messages = [{"role": "user", "content": "hello"}]
        r1 = chat.complete(messages)
        r2 = chat.complete(messages)
        assert r1.content == "first answer"
        assert r2.content == "second answer"

    def test_response_shape_and_determinism(self):
        chat = FakeChat(["hello world"])
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "say hi"},
        ]
        response = chat.complete(messages)
        assert isinstance(response, ChatResponse)
        assert response.content == "hello world"
        assert response.model == "fake-chat"
        # Deterministic token counts: prompt_tokens = total words across messages,
        # completion_tokens = word count of the scripted response.
        assert response.prompt_tokens == 2 + 2  # "be brief" + "say hi"
        assert response.completion_tokens == 2  # "hello world"
        # Determinism: the same scripted input yields the same numbers.
        again = FakeChat(["hello world"]).complete(messages)
        assert again.prompt_tokens == response.prompt_tokens
        assert again.completion_tokens == response.completion_tokens

    def test_exhausting_scripted_responses_raises_chat_error(self):
        chat = FakeChat(["only one"])
        chat.complete([{"role": "user", "content": "q"}])
        with pytest.raises(ChatError, match="no scripted response"):
            chat.complete([{"role": "user", "content": "q2"}])

    def test_streaming_raises_not_implemented(self):
        with pytest.raises(NotImplementedError):
            FakeChat(["x"]).complete([{"role": "user", "content": "q"}], stream=True)

    def test_empty_response_list_is_exhausted_immediately(self):
        chat = FakeChat([])
        with pytest.raises(ChatError, match="no scripted response"):
            chat.complete([{"role": "user", "content": "q"}])


# ---------------------------------------------------------------------------------
# OpenAICompatibleChat (httpx.MockTransport)
# ---------------------------------------------------------------------------------


BASE_URL = "https://mock.example/v1"


def ok_response(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    assert payload["model"] == "test/model"
    assert request.url == f"{BASE_URL}/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    return httpx.Response(
        200,
        json={
            "model": "test/model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello there"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        },
    )


def make_chat(handler, api_key: str = "test-key"):
    sleeps: list[float] = []
    chat = OpenAICompatibleChat(
        base_url=BASE_URL,
        model="test/model",
        api_key=api_key,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    return chat, sleeps


class TestOpenAICompatibleChat:
    def test_success_parses_content_and_usage(self):
        chat, _ = make_chat(ok_response)
        response = chat.complete([{"role": "user", "content": "hi"}])

        assert isinstance(response, ChatResponse)
        assert response.content == "hello there"
        assert response.prompt_tokens == 7
        assert response.completion_tokens == 3
        assert response.model == "test/model"

    def test_sends_chat_completions_payload(self):
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            assert payload["model"] == "test/model"
            assert payload["stream"] is False
            assert payload["messages"] == [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ]
            seen.append(payload)
            return ok_response(request)

        chat, _ = make_chat(handler)
        chat.complete(
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ]
        )
        assert seen  # the handler ran, assertions inside it were exercised

    def test_retry_on_429_then_200_succeeds_after_one_retry(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return ok_response(request)

        chat, sleeps = make_chat(handler)
        response = chat.complete([{"role": "user", "content": "hi"}])

        assert calls["n"] == 2
        assert response.content == "hello there"
        assert sleeps == [2.0]  # Retry-After honored; no sleep after the success

    def test_non_retryable_4xx_raises_chat_error_immediately(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, text="bad key")

        chat, sleeps = make_chat(handler)
        with pytest.raises(ChatError, match="non-retryable"):
            chat.complete([{"role": "user", "content": "hi"}])
        assert calls["n"] == 1
        assert sleeps == []

    def test_exhausting_retries_on_repeated_500s_raises_chat_error(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(500, text="boom")

        chat, sleeps = make_chat(handler)
        with pytest.raises(ChatError, match="failed after 5 attempts"):
            chat.complete([{"role": "user", "content": "hi"}])
        assert calls["n"] == 5
        assert len(sleeps) == 4  # no sleep after the final attempt
        # Exponential backoff: 0.5, 1.0, 2.0, 4.0
        assert sleeps == [0.5, 1.0, 2.0, 4.0]

    def test_transport_errors_are_retried(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                raise httpx.ConnectError("connection refused")
            return ok_response(request)

        chat, _ = make_chat(handler)
        response = chat.complete([{"role": "user", "content": "hi"}])
        assert response.content == "hello there"
        assert calls["n"] == 3

    def test_malformed_response_raises_chat_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            # Missing choices/usage keys entirely.
            return httpx.Response(200, json={"model": "test/model"})

        chat, _ = make_chat(handler)
        with pytest.raises(ChatError, match="could not parse"):
            chat.complete([{"role": "user", "content": "hi"}])

    def test_streaming_raises_not_implemented(self):
        chat, _ = make_chat(ok_response)
        with pytest.raises(NotImplementedError):
            chat.complete([{"role": "user", "content": "hi"}], stream=True)

    def test_no_api_key_omits_authorization_header(self):
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers.get("Authorization")
            # Don't reuse ok_response() — it asserts the Authorization header is set.
            return httpx.Response(
                200,
                json={
                    "model": "test/model",
                    "choices": [
                        {"message": {"role": "assistant", "content": "ok"}}
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

        chat, _ = make_chat(handler, api_key="")
        chat.complete([{"role": "user", "content": "hi"}])
        assert seen["auth"] is None
