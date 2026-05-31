# tests/test_openai_provider.py
from amar.providers.base import Completion, Usage, ProviderError


def test_completion_carries_content_and_usage():
    c = Completion(content="hello", usage=Usage(prompt_tokens=3, completion_tokens=5))
    assert c.content == "hello"
    assert c.usage.completion_tokens == 5


def test_usage_defaults_zero():
    assert Usage().prompt_tokens == 0
    assert Usage().completion_tokens == 0


def test_provider_error_is_exception():
    assert issubclass(ProviderError, Exception)
