"""LLM configuration: provider/model/base URL per agent, keys from env vars only."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .client import LLMClient, LLMConfigError


class ModelConfig(BaseModel):
    provider: str = "openai_compat"
    model: str
    base_url: str
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 120.0
    max_retries: int = 3
    backoff_base_s: float = 1.0
    supports_json_mode: bool = True


class LLMSettings(BaseModel):
    default: ModelConfig
    agents: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def for_agent(self, name: str) -> ModelConfig:
        merged = {**self.default.model_dump(), **self.agents.get(name, {})}
        return ModelConfig.model_validate(merged)


def load_settings(path: str | Path) -> LLMSettings:
    with open(path, "r", encoding="utf-8") as fh:
        return LLMSettings.model_validate(yaml.safe_load(fh))


def build_client(cfg: ModelConfig, **kwargs: Any) -> LLMClient:
    if cfg.provider == "openai_compat":
        from .openai_compat import OpenAICompatClient

        return OpenAICompatClient(cfg, **kwargs)
    raise LLMConfigError(f"unknown LLM provider {cfg.provider!r}")
