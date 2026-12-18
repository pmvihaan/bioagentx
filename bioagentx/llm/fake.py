"""Scripted LLM client for tests (no network)."""
from __future__ import annotations

from typing import Callable

from .client import LLMResponse, Message


class FakeLLMClient:
    """Each call pops the next scripted item: str (content), Exception (raised) or callable(messages)->str."""

    def __init__(self, responses: list, *, provider: str = "fake", model: str = "fake-model"):
        self._responses = list(responses)
        self.provider = provider
        self.model = model
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], *, json_mode: bool = False) -> LLMResponse:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("FakeLLMClient: no scripted responses left")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Callable):
            item = item(messages)
        return LLMResponse(
            content=item, model=self.model, provider=self.provider,
            prompt_tokens=10, completion_tokens=len(item) // 4, latency_s=0.0,
        )
