"""Provider-independent LLM interface."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """Base class for LLM-layer errors."""


class LLMConfigError(LLMError):
    """Invalid or incomplete configuration (e.g. missing API key env var)."""


class LLMTransportError(LLMError):
    """Communication failure (after bounded retries, or non-retryable HTTP error)."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LLMResponseError(LLMError):
    """Transport succeeded but the response envelope was unusable."""


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    attempts: int = 1


Message = dict[str, str]


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(self, messages: list[Message], *, json_mode: bool = False) -> LLMResponse: ...
