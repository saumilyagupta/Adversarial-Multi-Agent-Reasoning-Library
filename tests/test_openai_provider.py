# tests/test_openai_provider.py
from unittest.mock import MagicMock

from amar.providers.base import Completion, ProviderError, Usage
from amar.providers.openai_provider import OpenAIProvider


def test_completion_carries_content_and_usage():
    c = Completion(content="hello", usage=Usage(prompt_tokens=3, completion_tokens=5))
    assert c.content == "hello"
    assert c.usage.completion_tokens == 5


def test_usage_defaults_zero():
    assert Usage().prompt_tokens == 0
    assert Usage().completion_tokens == 0


def test_provider_error_is_exception():
    assert issubclass(ProviderError, Exception)


# ---------------------------------------------------------------------------
# OpenAIProvider tests (Task 5)
# ---------------------------------------------------------------------------


def _fake_openai_response(content):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = 7
    resp.usage.completion_tokens = 11
    return resp


def test_openai_provider_returns_raw_content_and_usage(monkeypatch):
    provider = OpenAIProvider(model="test-model", base_url="http://x/v1", api_key="EMPTY")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _fake_openai_response('{"agent_id":"a","raw_answer":"X"}')

    provider._client.chat.completions.create = fake_create

    result = provider.complete(
        [{"role": "user", "content": "hi"}],
        temperature=0.0, seed=42,
        response_format={"type": "json_object"},
    )

    assert result.content == '{"agent_id":"a","raw_answer":"X"}'
    assert result.usage.prompt_tokens == 7
    assert result.usage.completion_tokens == 11
    assert captured["temperature"] == 0.0
    assert captured["seed"] == 42
    assert captured["response_format"] == {"type": "json_object"}


def test_openai_provider_wraps_errors():
    import pytest
    provider = OpenAIProvider(model="m")

    def boom(**kwargs):
        raise RuntimeError("network down")

    provider._client.chat.completions.create = boom
    with pytest.raises(ProviderError):
        provider.complete([{"role": "user", "content": "hi"}])


def test_openai_provider_omits_unset_optional_params():
    # Strict OpenAI-compatible backends (e.g. Gemini) reject seed=null /
    # unknown fields. When optional params are None, they must NOT be sent.
    provider = OpenAIProvider(model="m")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _fake_openai_response('{"agent_id":"a","raw_answer":"X"}')

    provider._client.chat.completions.create = fake_create

    provider.complete([{"role": "user", "content": "hi"}])  # all optionals default None

    assert "seed" not in captured
    assert "response_format" not in captured
    assert "max_tokens" not in captured
    assert "temperature" not in captured  # some models reject it


def test_response_without_choices_is_a_provider_error():
    import pytest
    provider = OpenAIProvider(model="m")
    resp = MagicMock()
    resp.choices = []
    provider._client.chat.completions.create = lambda **kwargs: resp
    with pytest.raises(ProviderError, match="no choices"):
        provider.complete([{"role": "user", "content": "hi"}])
