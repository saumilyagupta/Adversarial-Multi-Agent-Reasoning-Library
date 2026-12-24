# tests/conftest.py
import pytest

from amar.providers.base import Completion, Usage


class FakeProvider:
    """Deterministic LLMProvider for tests. Returns queued contents in order, repeating the last;
    records every call for assertions."""

    def __init__(self, contents: list[str]):
        self._contents = list(contents)
        self.calls = []

    def complete(self, messages, *, temperature=None, seed=None,
                 response_format=None, max_tokens=None) -> Completion:
        self.calls.append({
            "messages": messages, "temperature": temperature,
            "seed": seed, "response_format": response_format, "max_tokens": max_tokens,
        })
        content = self._contents.pop(0) if len(self._contents) > 1 else (self._contents or ["{}"])[0]
        return Completion(content=content, usage=Usage(1, 1))


class FakeRAGStore:
    """Counts search() calls; returns fixed results."""

    def __init__(self, results=None):
        self.search_count = 0
        self.last_query = None
        self._results = results or []

    def search(self, query, k=5):
        self.search_count += 1
        self.last_query = query
        return self._results


@pytest.fixture
def fake_provider_factory():
    return lambda contents: FakeProvider(contents)


@pytest.fixture
def fake_rag_factory():
    return lambda results=None: FakeRAGStore(results)
