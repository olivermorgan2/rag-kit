"""Application configuration.

Layering: defaults here < config.yaml < environment variables (.env supported).
API keys come ONLY from the environment — never from config.yaml.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGKIT_", env_file=".env", extra="ignore")

    # Storage — everything lives under data_dir.
    data_dir: Path = Path("data")

    # Server. Host is intentionally not configurable: v1 supports localhost only.
    port: int = 8642

    # Embeddings
    embedding_provider: str = "openai_compatible"  # or "local"
    embedding_base_url: str = "https://openrouter.ai/api/v1"
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_price_per_mtok: float = 0.02  # USD per million tokens, for cost estimates
    embedding_batch_size: int = 64
    api_key: str = ""  # RAGKIT_API_KEY or OPENROUTER_API_KEY (see resolve_api_key)

    # Chat (LLM) layer — same provider/model/base_url pattern as embeddings.
    chat_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "anthropic/claude-haiku-4.5"

    # Chunking
    chunking_strategy: str = "sentence"  # sentence | token | semantic | structure
    chunk_target_tokens: int = 800
    chunk_overlap_tokens: int = 0

    # Search
    top_k: int = 10
    max_context_tokens: int = 2500

    # Scanning
    max_file_size_mb: int = 50
    include_hidden: bool = False

    @property
    def host(self) -> str:
        return "127.0.0.1"

    def resolve_api_key(self) -> str:
        import os

        return self.api_key or os.environ.get("OPENROUTER_API_KEY", "")


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings, merging config.yaml (if present) under environment variables."""
    path = config_path or Path("config.yaml")
    file_values: dict = {}
    if path.exists():
        file_values = yaml.safe_load(path.read_text()) or {}
    # Security NFR: API keys come from the environment ONLY. A key placed in
    # config.yaml is ignored rather than silently honored.
    file_values.pop("api_key", None)
    # Init kwargs outrank env sources in pydantic-settings, so passing every
    # yaml key would invert the documented precedence (defaults < config.yaml
    # < environment). Drop yaml keys the environment / .env already sets and
    # pass only the remainder as init kwargs.
    env_set_fields = Settings().model_fields_set
    file_values = {k: v for k, v in file_values.items() if k not in env_set_fields}
    return Settings(**file_values)
