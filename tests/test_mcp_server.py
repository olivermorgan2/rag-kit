"""MCP tool functions, exercised directly (no MCP client needed)."""

from __future__ import annotations

import pytest

from rag_kit import mcp_server


@pytest.fixture()
def home(tmp_path, monkeypatch):
    home = tmp_path / "rk-home"
    monkeypatch.setenv("RAGKIT_HOME", str(home))
    return home


@pytest.fixture()
def corpus(tmp_path):
    folder = tmp_path / "book"
    folder.mkdir()
    (folder / "ch1.md").write_text(
        "# Jidoka\n\nStop the line when you detect a defect. Quality is built in.\n"
    )
    (folder / "ch2.md").write_text(
        "# Kaizen\n\nContinuous improvement compounds. Small steps, every day.\n"
    )
    return folder


def test_list_models_has_curated_entries_and_local():
    out = mcp_server.list_models()
    ids = [m["id"] for m in out["models"]]
    assert "openai/text-embedding-3-small" in ids
    assert "local" in ids
    assert out["note"]  # explains any-OpenRouter-ID + local option


def test_list_collections_empty(home):
    out = mcp_server.list_collections()
    assert out == {"collections": [], "pruned": []}


def test_provider_for_model_mapping():
    assert mcp_server._provider_for_model("local") == ("local", "all-MiniLM-L6-v2", 0.0)
    assert mcp_server._provider_for_model("fake") == ("fake", "fake", 0.0)
    provider, model, price = mcp_server._provider_for_model("openai/text-embedding-3-large")
    assert (provider, model) == ("openai_compatible", "openai/text-embedding-3-large")
    assert price == 0.13
    # Unknown IDs pass through with the default price.
    provider, model, price = mcp_server._provider_for_model("someorg/new-embedder")
    assert (provider, model, price) == ("openai_compatible", "someorg/new-embedder", 0.02)
