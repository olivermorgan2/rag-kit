"""Tests for rag_kit/config.py: layering and API-key handling.

PRD security NFR: API keys come from the environment only — never config.yaml.
Documented layering: defaults < config.yaml < environment variables.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_kit.config import Settings, load_settings


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run in an empty cwd (no stray .env) with no RAGKIT_/OPENROUTER_ vars."""
    monkeypatch.chdir(tmp_path)
    for name in list(__import__("os").environ):
        if name.startswith("RAGKIT_") or name == "OPENROUTER_API_KEY":
            monkeypatch.delenv(name, raising=False)


def write_config(tmp_path: Path, text: str) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(text)
    return cfg


def test_defaults_when_nothing_is_configured(tmp_path: Path) -> None:
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.port == Settings().port
    assert settings.api_key == ""


def test_config_yaml_overrides_defaults(tmp_path: Path) -> None:
    cfg = write_config(tmp_path, "port: 9999\ntop_k: 5\n")
    settings = load_settings(cfg)
    assert settings.port == 9999
    assert settings.top_k == 5


def test_environment_overrides_config_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = write_config(tmp_path, "port: 9999\ntop_k: 5\nembedding_provider: openai_compatible\n")
    monkeypatch.setenv("RAGKIT_PORT", "1234")
    monkeypatch.setenv("RAGKIT_EMBEDDING_PROVIDER", "local")
    settings = load_settings(cfg)
    assert settings.port == 1234  # env wins over config.yaml
    assert settings.embedding_provider == "local"  # env wins over config.yaml
    assert settings.top_k == 5  # yaml still wins over defaults


def test_api_key_is_never_read_from_config_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = write_config(tmp_path, "api_key: from-config-yaml\n")
    settings = load_settings(cfg)
    assert settings.api_key == ""
    assert settings.resolve_api_key() == ""

    # and it cannot shadow a key supplied via the environment
    monkeypatch.setenv("RAGKIT_API_KEY", "from-env")
    assert load_settings(cfg).resolve_api_key() == "from-env"


def test_openrouter_api_key_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = write_config(tmp_path, "api_key: from-config-yaml\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-env")
    assert load_settings(cfg).resolve_api_key() == "openrouter-env"
