"""OpenAI-compatible chat-completions client (stdlib only, injectable transport)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable

from .client import LLMConfigError, LLMResponse, LLMResponseError, LLMTransportError, Message
from .config import ModelConfig

# transport(url, headers, body, timeout) -> (status, lower-cased headers, body bytes)
Transport = Callable[[str, dict, bytes, float], tuple[int, dict, bytes]]


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


class OpenAICompatClient:
    def __init__(
        self,
        config: ModelConfig,
        *,
        api_key: str | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = config
        self.provider = config.provider
        self.model = config.model
        key = api_key
        if key is None and config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise LLMConfigError(f"environment variable {config.api_key_env} is not set")
        self._key = key
        self._transport = transport or _urllib_transport
        self._sleep = sleep

    def complete(self, messages: list[Message], *, json_mode: bool = False) -> LLMResponse:
        body: dict = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if json_mode and self.cfg.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "User-Agent": "bioagentx/0.1"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(body).encode()

        start = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            status, resp_headers, raw, reason = None, {}, b"", ""
            try:
                status, resp_headers, raw = self._transport(url, headers, payload, self.cfg.timeout_s)
            except (TimeoutError, OSError) as exc:  # includes URLError, socket errors
                reason = f"network error: {exc}"
            else:
                if 200 <= status < 300:
                    return self._parse(raw, attempt, start)
                if not (status == 429 or status >= 500):
                    raise LLMTransportError(
                        f"HTTP {status}: {raw[:200]!r}", status=status, retryable=False
                    )
                reason = f"HTTP {status}"
            if attempt > self.cfg.max_retries:
                raise LLMTransportError(
                    f"{reason} after {attempt} attempts", status=status, retryable=True
                )
            self._sleep(self._delay(attempt, resp_headers))

    def _delay(self, attempt: int, headers: dict) -> float:
        try:
            return min(float(headers["retry-after"]), 60.0)
        except (KeyError, ValueError):
            return min(self.cfg.backoff_base_s * 2 ** (attempt - 1), 30.0)

    def _parse(self, raw: bytes, attempts: int, start: float) -> LLMResponse:
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"unusable response envelope: {exc}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("empty completion content")
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model=data.get("model", self.cfg.model),
            provider=self.provider,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=time.monotonic() - start,
            attempts=attempts,
        )
