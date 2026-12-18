import json

import pytest

from bioagentx.llm import LLMConfigError, LLMResponseError, LLMTransportError, LLMSettings, ModelConfig, load_settings
from bioagentx.llm.openai_compat import OpenAICompatClient

OK = json.dumps({"choices": [{"message": {"content": "{\"a\": 1}"}}], "model": "m",
                 "usage": {"prompt_tokens": 5, "completion_tokens": 7}}).encode()


def cfg(**kw):
    return ModelConfig(model="m", base_url="http://x/v1", max_retries=2, **kw)


def scripted(*items):
    calls = []

    def transport(url, headers, body, timeout):
        calls.append((url, headers, json.loads(body), timeout))
        item = items[min(len(calls) - 1, len(items) - 1)]
        if isinstance(item, Exception):
            raise item
        return item
    return transport, calls


def client(transport, **kw):
    sleeps = []
    return OpenAICompatClient(cfg(**kw), api_key="k", transport=transport, sleep=sleeps.append), sleeps


def test_success_usage_and_json_mode():
    t, calls = scripted((200, {}, OK))
    c, _ = client(t)
    r = c.complete([{"role": "user", "content": "hi"}], json_mode=True)
    assert r.content == '{"a": 1}' and r.prompt_tokens == 5 and r.completion_tokens == 7 and r.attempts == 1
    assert calls[0][0] == "http://x/v1/chat/completions"
    assert calls[0][1]["Authorization"] == "Bearer k"
    assert calls[0][2]["response_format"] == {"type": "json_object"}


def test_json_mode_can_be_disabled():
    t, calls = scripted((200, {}, OK))
    c, _ = client(t, supports_json_mode=False)
    c.complete([], json_mode=True)
    assert "response_format" not in calls[0][2]


def test_rate_limit_then_success_honours_retry_after():
    t, calls = scripted((429, {"retry-after": "3"}, b""), (200, {}, OK))
    c, sleeps = client(t)
    r = c.complete([])
    assert r.attempts == 2 and sleeps == [3.0]


def test_server_error_retries_are_bounded():
    t, calls = scripted((503, {}, b"down"))
    c, sleeps = client(t)
    with pytest.raises(LLMTransportError) as e:
        c.complete([])
    assert len(calls) == 3 and e.value.retryable and len(sleeps) == 2
    assert sleeps == [1.0, 2.0]  # exponential backoff


def test_timeout_is_retried_then_raised():
    t, calls = scripted(TimeoutError("timed out"))
    c, _ = client(t)
    with pytest.raises(LLMTransportError, match="network error"):
        c.complete([])
    assert len(calls) == 3


def test_timeout_then_success():
    t, _ = scripted(TimeoutError("t"), (200, {}, OK))
    c, _ = client(t)
    assert c.complete([]).attempts == 2


def test_client_error_not_retried():
    t, calls = scripted((401, {}, b"bad key"))
    c, _ = client(t)
    with pytest.raises(LLMTransportError) as e:
        c.complete([])
    assert len(calls) == 1 and not e.value.retryable and e.value.status == 401


@pytest.mark.parametrize("body", [b"not json", b"{}", json.dumps({"choices": []}).encode(),
                                  json.dumps({"choices": [{"message": {"content": ""}}]}).encode()])
def test_unusable_envelope(body):
    t, _ = scripted((200, {}, body))
    c, _ = client(t)
    with pytest.raises(LLMResponseError):
        c.complete([])


def test_missing_api_key_env(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        OpenAICompatClient(cfg(api_key_env="MY_KEY"))
    monkeypatch.setenv("MY_KEY", "abc")
    assert OpenAICompatClient(cfg(api_key_env="MY_KEY"))._key == "abc"


def test_per_agent_settings_and_yaml(tmp_path):
    p = tmp_path / "llm.yaml"
    p.write_text("default: {model: big, base_url: 'http://a/v1', temperature: 0.1}\n"
                 "agents:\n  planning: {model: small, base_url: 'http://b/v1', max_tokens: 99}\n")
    s = load_settings(p)
    assert s.for_agent("research").model == "big"
    pl = s.for_agent("planning")
    assert (pl.model, pl.base_url, pl.max_tokens, pl.temperature) == ("small", "http://b/v1", 99, 0.1)
