# Phase 0 — Foundation & Correctness Implementation Plan

**Status:** Archived. Implemented on `phase0-foundation`; remaining gaps are in [GAP_ANALYSIS.md](../GAP_ANALYSIS.md)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the `src/core` engine correct, reproducible, installable, and tested, and establish the plugin seams (provider, structured I/O) the balanced-library goal requires.

**Architecture:** Rename `src/` → `amar/` as a real package. Introduce a thin `LLMProvider` seam that returns RAW model text (no destructive pre-parsing), a single `parse_structured` that validates output into Pydantic schemas, and split the overloaded `Agent.ask()` into explicit `answer()` and `critique()` methods that each retrieve RAG once and send exactly one schema. Replace `print`/blanket-`except` with structured logging and typed errors. All tested against a deterministic `FakeProvider` — no network.

**Tech Stack:** Python 3.10+, Pydantic v2, `openai` SDK, `pytest` + `pytest-cov`, `ruff`/`black` (dev), FAISS + sentence-transformers (existing RAG, unchanged).

---

## Pre-flight notes

- **Package move scope:** Phase 0 renames `src/` → `amar/` and adds three new subpackages: `amar/providers/`, `amar/io/`, `amar/observability/`. Existing modules (`core/`, `RAG/`, `llm/`, `cot/`) keep their relative imports and locations to minimize churn. Relocating `inference.py`/`argument.py` into `amar/orchestration/` is a pure move deferred to Phase 1 (no behavior change). `src/schemas/models.py` moves to `amar/io/schemas.py` (single schema source).
- **The old `src/llm/llm.py` is left in place but unused** by the new code path. Its removal is a Phase 1 audit task. Do not delete it in Phase 0.
- **The duplicate advanced stack** (`amar/agents/`, `amar/pipeline/`) is untouched and out of the new import graph.
- After `git mv src amar`, existing intra-package relative imports keep working. Only `amar/core/agent.py` (rewritten here) and `main.py` need import edits.

---

## File Structure

```
pyproject.toml                       # CREATE — installable package config
amar/                                # RENAMED from src/ (git mv)
├── __init__.py                      # MODIFY — package version export
├── providers/                       # CREATE
│   ├── __init__.py
│   ├── base.py                      # Protocol, Completion, Usage, ProviderError
│   └── openai_provider.py           # OpenAI-compatible impl, returns raw content
├── io/                              # CREATE
│   ├── __init__.py
│   ├── schemas.py                   # MOVED from schemas/models.py (+ unchanged models)
│   └── parsing.py                   # parse_structured(), ParseError
├── observability/                   # CREATE
│   ├── __init__.py
│   └── logging.py                   # get_logger()
├── core/
│   ├── agent.py                     # REWRITE — answer()/critique(), RAG-once
│   ├── inference.py                 # MODIFY — infer() uses agent.answer(); error policy
│   ├── argument.py                  # MODIFY — uses agent.critique()
│   └── memory.py                    # unchanged
├── RAG/ ...                         # unchanged
tests/                               # CREATE
├── conftest.py                      # FakeProvider, FakeRAGStore fixtures
├── test_schemas.py
├── test_parsing.py
├── test_openai_provider.py
├── test_logging.py
├── test_agent_answer.py
├── test_agent_critique.py
├── test_inference.py
└── test_determinism.py
main.py                              # MODIFY — new imports + provider usage
README.md                            # MODIFY — import paths
```

---

## Task 1: Package skeleton + rename

**Files:**
- Create: `pyproject.toml`
- Rename: `src/` → `amar/` (git mv)
- Modify: `amar/__init__.py`

- [ ] **Step 1: Rename the package directory**

```bash
git mv src amar
```

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "amar"
version = "0.1.0"
description = "Adversarial Multi-Agent Reasoning Library"
requires-python = ">=3.10"
dependencies = [
    "openai>=1.0.0",
    "pydantic>=2.0.0",
    "faiss-cpu>=1.7.4",
    "sentence-transformers>=2.2.0",
    "PyPDF2>=3.0.0",
    "pandas>=2.0.0",
    "pyarrow>=10.0.0",
]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-cov>=4.0", "ruff>=0.1", "black>=23.0"]

[tool.setuptools.packages.find]
include = ["amar*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: Set `amar/__init__.py` version export**

```python
"""Adversarial Multi-Agent Reasoning Library."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Install editable**

Run: `pip install -e ".[dev]"`
Expected: `Successfully installed amar-0.1.0`

- [ ] **Step 5: Verify import works from any directory**

Run: `python -c "import amar; print(amar.__version__)"`
Expected: `0.1.0`

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml amar
git commit -m "chore: convert to installable amar package"
```

---

## Task 2: Structured schemas

**Files:**
- Create: `amar/io/__init__.py`
- Move: `amar/schemas/models.py` → `amar/io/schemas.py`
- Test: `tests/test_schemas.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schemas.py
from amar.io.schemas import AgentAnswer, Critique, IssueType, CritiqueSeverity


def test_agent_answer_defaults():
    a = AgentAnswer(agent_id="x", raw_answer="hello")
    assert a.confidence == 0.5
    assert a.sources == []
    assert a.reasoning == ""


def test_agent_answer_confidence_bounds():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        AgentAnswer(agent_id="x", raw_answer="y", confidence=1.5)


def test_critique_roundtrip_from_json():
    c = Critique.model_validate_json(
        '{"critic_agent_id":"a","target_agent_id":"b",'
        '"issue_type":"logical","description":"bad logic"}'
    )
    assert c.issue_type == IssueType.LOGICAL
    assert c.severity == CritiqueSeverity.MEDIUM
```

- [ ] **Step 2: Move the schema file**

```bash
mkdir -p amar/io
git mv amar/schemas/models.py amar/io/schemas.py
```

- [ ] **Step 3: Create `amar/io/__init__.py`**

```python
from .schemas import (
    AgentAnswer, Critique, CritiquePacket, Verdict,
    IssueType, CritiqueSeverity,
)
from .parsing import parse_structured, ParseError

__all__ = [
    "AgentAnswer", "Critique", "CritiquePacket", "Verdict",
    "IssueType", "CritiqueSeverity", "parse_structured", "ParseError",
]
```

> Note: `parsing` is created in Task 3. If running tests before Task 3, temporarily comment the parsing import. It is restored by Task 3.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add amar/io tests/test_schemas.py
git commit -m "refactor: promote schemas to amar/io single source of truth"
```

---

## Task 3: Structured output parser

**Files:**
- Create: `amar/io/parsing.py`
- Test: `tests/test_parsing.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_parsing.py
import pytest
from amar.io.parsing import parse_structured, ParseError
from amar.io.schemas import AgentAnswer


def test_parse_strict_json():
    out = parse_structured(
        '{"agent_id":"a","raw_answer":"hi","confidence":0.8}', AgentAnswer
    )
    assert out.raw_answer == "hi"
    assert out.confidence == 0.8


def test_parse_json_embedded_in_prose():
    content = 'Sure! Here is my answer:\n{"agent_id":"a","raw_answer":"hi"}\nDone.'
    out = parse_structured(content, AgentAnswer)
    assert out.raw_answer == "hi"


def test_parse_fenced_code_block():
    content = '```json\n{"agent_id":"a","raw_answer":"hi"}\n```'
    out = parse_structured(content, AgentAnswer)
    assert out.raw_answer == "hi"


def test_parse_unparseable_raises():
    with pytest.raises(ParseError):
        parse_structured("no json here at all", AgentAnswer)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_parsing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'amar.io.parsing'`

- [ ] **Step 3: Write minimal implementation**

```python
# amar/io/parsing.py
"""Single robust parser: raw model text -> validated Pydantic schema."""

import re
from typing import Iterator
from pydantic import BaseModel, ValidationError


class ParseError(ValueError):
    """Raised when model output cannot be parsed into the target schema."""


def _json_candidates(content: str) -> Iterator[str]:
    """Yield progressively looser JSON candidate substrings."""
    text = content.strip()
    yield text
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        yield fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        yield brace.group(0)


def parse_structured(content: str, schema: type[BaseModel]) -> BaseModel:
    """Parse model output into a validated schema instance.

    Tries strict JSON, then a fenced ```json block, then the first
    embedded {...} object. Raises ParseError if none validate.
    """
    last_err: Exception | None = None
    for candidate in _json_candidates(content):
        try:
            return schema.model_validate_json(candidate)
        except (ValidationError, ValueError) as e:
            last_err = e
            continue
    raise ParseError(
        f"Could not parse {schema.__name__} from output: {last_err}"
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_parsing.py -v`
Expected: 4 passed

- [ ] **Step 5: Restore parsing import in `amar/io/__init__.py`**

If commented in Task 2 Step 3, uncomment the `from .parsing import ...` line now.

- [ ] **Step 6: Commit**

```bash
git add amar/io/parsing.py amar/io/__init__.py tests/test_parsing.py
git commit -m "feat: add single structured-output parser with explicit ParseError"
```

---

## Task 4: Provider base contract

**Files:**
- Create: `amar/providers/__init__.py`, `amar/providers/base.py`
- Test: `tests/test_openai_provider.py` (base portion)

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_openai_provider.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'amar.providers'`

- [ ] **Step 3: Write minimal implementation**

```python
# amar/providers/base.py
"""LLM provider seam. Providers return RAW model text; they do not
parse domain JSON. Parsing lives in amar.io.parsing."""

from typing import Protocol, Optional
from dataclasses import dataclass


class ProviderError(Exception):
    """Raised when an LLM provider call fails."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage = Usage()


class LLMProvider(Protocol):
    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion: ...
```

```python
# amar/providers/__init__.py
from .base import LLMProvider, Completion, Usage, ProviderError
from .openai_provider import OpenAIProvider

__all__ = ["LLMProvider", "Completion", "Usage", "ProviderError", "OpenAIProvider"]
```

> Note: `OpenAIProvider` is created in Task 5. Temporarily comment its import line if running tests now; Task 5 restores it.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_openai_provider.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add amar/providers/base.py amar/providers/__init__.py tests/test_openai_provider.py
git commit -m "feat: add LLMProvider protocol returning raw content"
```

---

## Task 5: OpenAI-compatible provider

**Files:**
- Create: `amar/providers/openai_provider.py`
- Test: `tests/test_openai_provider.py` (append)

- [ ] **Step 1: Write the failing test (append to file)**

```python
# tests/test_openai_provider.py  (append)
from unittest.mock import MagicMock
from amar.providers.openai_provider import OpenAIProvider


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
    # forwards generation controls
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_openai_provider.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'amar.providers.openai_provider'`

- [ ] **Step 3: Write minimal implementation**

```python
# amar/providers/openai_provider.py
"""OpenAI-compatible provider (works with vLLM, local servers, etc.)."""

from typing import Optional
from openai import OpenAI

from .base import Completion, Usage, ProviderError


class OpenAIProvider:
    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: str = "EMPTY",
    ):
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion:
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                seed=seed,
                response_format=response_format,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001 — re-raised as typed error
            raise ProviderError(f"LLM call failed: {e}") from e

        msg = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        usage = Usage(u.prompt_tokens, u.completion_tokens) if u else Usage()
        return Completion(content=msg, usage=usage)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_openai_provider.py -v`
Expected: 5 passed

- [ ] **Step 5: Restore the OpenAIProvider import in `amar/providers/__init__.py`**

Uncomment the `from .openai_provider import OpenAIProvider` line if commented in Task 4.

- [ ] **Step 6: Commit**

```bash
git add amar/providers/openai_provider.py amar/providers/__init__.py tests/test_openai_provider.py
git commit -m "feat: add OpenAI-compatible provider returning raw content + usage"
```

---

## Task 6: Observability logging

**Files:**
- Create: `amar/observability/__init__.py`, `amar/observability/logging.py`
- Test: `tests/test_logging.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_logging.py
import logging
from amar.observability.logging import get_logger


def test_get_logger_namespaced():
    log = get_logger("agent")
    assert log.name == "amar.agent"


def test_library_does_not_configure_root(caplog):
    # Library must not attach handlers to the root logger on import.
    root = logging.getLogger()
    before = list(root.handlers)
    get_logger("x").info("hello")
    assert list(root.handlers) == before
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_logging.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'amar.observability'`

- [ ] **Step 3: Write minimal implementation**

```python
# amar/observability/logging.py
"""Library logging. Emits under the 'amar' namespace. Does NOT configure
root logging — applications own that."""

import logging


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"amar.{name}")
    logger.addHandler(logging.NullHandler())
    return logger
```

```python
# amar/observability/__init__.py
from .logging import get_logger

__all__ = ["get_logger"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_logging.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add amar/observability tests/test_logging.py
git commit -m "feat: add namespaced library logging without root side effects"
```

---

## Task 7: Shared test fixtures

**Files:**
- Create: `tests/conftest.py`

- [ ] **Step 1: Write the fixtures**

```python
# tests/conftest.py
import pytest
from amar.providers.base import Completion, Usage


class FakeProvider:
    """Deterministic LLMProvider for tests. Returns queued contents in order;
    records every call for assertions."""

    def __init__(self, contents: list[str]):
        self._contents = list(contents)
        self.calls = []

    def complete(self, messages, *, temperature=0.7, seed=None,
                 response_format=None, max_tokens=None) -> Completion:
        self.calls.append({
            "messages": messages, "temperature": temperature,
            "seed": seed, "response_format": response_format,
        })
        content = self._contents.pop(0) if self._contents else "{}"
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
```

- [ ] **Step 2: Verify collection works**

Run: `pytest tests/ -q --collect-only`
Expected: collects existing tests, no errors

- [ ] **Step 3: Commit**

```bash
git add tests/conftest.py
git commit -m "test: add FakeProvider and FakeRAGStore fixtures"
```

---

## Task 8: Agent.answer() — RAG-once, single schema (fixes P0)

**Files:**
- Rewrite: `amar/core/agent.py`
- Test: `tests/test_agent_answer.py`

- [ ] **Step 1: Write the failing test (the P0 regression)**

```python
# tests/test_agent_answer.py
from amar.core.agent import Agent
from amar.io.schemas import AgentAnswer


def test_obedient_json_populates_answer(fake_provider_factory):
    # The exact case the OLD code dropped: model obeys the JSON spec.
    provider = fake_provider_factory([
        '{"agent_id":"a1","raw_answer":"Use microservices","confidence":0.82,'
        '"reasoning":"scales better"}'
    ])
    agent = Agent(prompt="You are an architect.", provider=provider, name="a1")

    result = agent.answer("Should we migrate?")

    assert isinstance(result, AgentAnswer)
    assert result.raw_answer == "Use microservices"   # OLD code returned ""
    assert result.confidence == 0.82                    # OLD code returned 0.5


def test_answer_retrieves_rag_once(fake_provider_factory, fake_rag_factory):
    from amar.RAG.faiss_store import SearchResult
    store = fake_rag_factory([
        SearchResult(content="doc text", source="r.pdf", score=0.9, metadata={})
    ])
    provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok"}'])
    agent = Agent(prompt="p", provider=provider, name="a", rag_store=store, rag_k=3)

    result = agent.answer("query")

    assert store.search_count == 1                      # OLD code searched twice
    assert result.sources == ["r.pdf"]


def test_answer_requests_json_response_format(fake_provider_factory):
    provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok"}'])
    agent = Agent(prompt="p", provider=provider, name="a")
    agent.answer("q", seed=7)
    call = provider.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["seed"] == 7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent_answer.py -v`
Expected: FAIL — current `Agent.__init__` has no `provider=` param / no `answer()` method

- [ ] **Step 3: Rewrite `amar/core/agent.py`**

```python
"""Agent: prompt + provider + optional memory + optional RAG.

Two explicit operations:
- answer():   independent answer to a query        -> AgentAnswer
- critique(): structured critique of another answer -> Critique
"""

from typing import Optional

from amar.providers.base import LLMProvider, ProviderError
from amar.io.schemas import AgentAnswer, Critique
from amar.io.parsing import parse_structured, ParseError
from amar.observability.logging import get_logger
from amar.core.memory import Memory, SharedMemory

logger = get_logger("agent")

_ANSWER_FORMAT = (
    'Respond ONLY with a JSON object: '
    '{"agent_id": "<id>", "raw_answer": "<answer>", '
    '"confidence": <0.0-1.0>, "reasoning": "<why>"}'
)
_CRITIQUE_FORMAT = (
    'Respond ONLY with a JSON object: '
    '{"critic_agent_id":"<id>","target_agent_id":"<id>",'
    '"issue_type":"logical|factual|completeness","description":"<issue>",'
    '"severity":"low|medium|high|critical","suggested_fix":"<fix or null>"}'
)


class Agent:
    _counter = 0

    def __init__(
        self,
        prompt: str,
        provider: LLMProvider,
        *,
        memory: bool = False,
        shared_memory: Optional[SharedMemory] = None,
        rag_store=None,
        rag_k: int = 5,
        agenttype: str = "default",
        name: Optional[str] = None,
    ):
        Agent._counter += 1
        self.name = name or f"agent_{Agent._counter}"
        self.prompt = prompt
        self.agenttype = agenttype
        self.rag_k = rag_k
        self._provider = provider
        self._rag_store = rag_store
        self._shared_memory = shared_memory
        self._memory = Memory() if (memory and shared_memory is None) else None

    # ---- context helpers -------------------------------------------------

    def _memory_context(self) -> str:
        if self._shared_memory:
            return self._shared_memory.get_context_string()
        if self._memory:
            return self._memory.get_context_string()
        return ""

    def _rag_context(self, rag_query: str) -> tuple[str, list[str]]:
        """Retrieve RAG context ONCE. Returns (context_text, sources)."""
        if not self._rag_store:
            return "", []
        results = self._rag_store.search(rag_query, k=self.rag_k)
        if not results:
            return "", []
        parts = ["## Relevant Context from Documents:"]
        sources: list[str] = []
        for r in results:
            parts.append(f"\n---\n{r.content}")
            if r.source and r.source not in sources:
                sources.append(r.source)
        return "\n".join(parts), sources

    def _build_system(self, extra: str, fmt: str, rag_text: str) -> str:
        parts = [self.prompt]
        mem = self._memory_context()
        if mem:
            parts.append(mem)
        if rag_text:
            parts.append(rag_text)
        if extra:
            parts.append(extra)
        parts.append(f"\n## Response Format\n{fmt}")
        return "\n\n".join(parts)

    # ---- operations ------------------------------------------------------

    def answer(self, query: str, context: str = "", *, seed: Optional[int] = None) -> AgentAnswer:
        rag_text, sources = self._rag_context(query)   # single retrieval
        system = self._build_system(context, _ANSWER_FORMAT, rag_text)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ]
        completion = self._provider.complete(
            messages, response_format={"type": "json_object"}, seed=seed
        )
        try:
            result = parse_structured(completion.content, AgentAnswer)
        except ParseError:
            logger.warning("[%s] answer parse failed; using raw text", self.name)
            result = AgentAnswer(agent_id=self.name, raw_answer=completion.content)
        # enforce identity + attach sources from the single retrieval
        result = result.model_copy(update={"agent_id": self.name, "sources": sources})
        if self._shared_memory:
            self._shared_memory.add(query, result.raw_answer, agent_id=self.name)
        elif self._memory:
            self._memory.add(query, result.raw_answer)
        return result

    def critique(
        self,
        target: AgentAnswer,
        rules: str,
        *,
        topic: str = "",
        seed: Optional[int] = None,
    ) -> Critique:
        # RAG query is the TOPIC, not the critique blob (fixes irrelevant retrieval)
        rag_text, _ = self._rag_context(topic or target.raw_answer)
        user = (
            f"{rules}\n\n## Answer to critique (from {target.agent_id})\n"
            f"{target.raw_answer}\n\nConfidence: {target.confidence:.0%}"
        )
        system = self._build_system("", _CRITIQUE_FORMAT, rag_text)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        completion = self._provider.complete(
            messages, response_format={"type": "json_object"}, seed=seed
        )
        try:
            result = parse_structured(completion.content, Critique)
        except ParseError:
            logger.warning("[%s] critique parse failed; using fallback", self.name)
            from amar.io.schemas import IssueType
            result = Critique(
                critic_agent_id=self.name,
                target_agent_id=target.agent_id,
                issue_type=IssueType.COMPLETENESS,
                description=completion.content,
            )
        return result.model_copy(
            update={"critic_agent_id": self.name, "target_agent_id": target.agent_id}
        )

    @property
    def has_rag(self) -> bool:
        return self._rag_store is not None

    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', type='{self.agenttype}', rag={self.has_rag})"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_agent_answer.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add amar/core/agent.py tests/test_agent_answer.py
git commit -m "fix: split Agent into answer()/critique(); RAG retrieved once; P0 answer no longer dropped"
```

---

## Task 9: Agent.critique() behavior

**Files:**
- Test: `tests/test_agent_critique.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_critique.py
from amar.core.agent import Agent
from amar.io.schemas import AgentAnswer, Critique, IssueType


def _target():
    return AgentAnswer(agent_id="other", raw_answer="The sky is green.", confidence=0.6)


def test_critique_returns_validated_critique(fake_provider_factory):
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"factual","description":"Sky is blue.","severity":"high"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c")

    result = agent.critique(_target(), rules="Check facts.")

    assert isinstance(result, Critique)
    assert result.issue_type == IssueType.FACTUAL
    assert result.severity.value == "high"
    assert result.critic_agent_id == "c"
    assert result.target_agent_id == "other"


def test_critique_rag_query_uses_topic_not_blob(fake_provider_factory, fake_rag_factory):
    from amar.RAG.faiss_store import SearchResult
    store = fake_rag_factory([SearchResult(content="x", source="s", score=0.5, metadata={})])
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"logical","description":"d"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c", rag_store=store)

    agent.critique(_target(), rules="Critique this.", topic="climate policy")

    assert store.search_count == 1
    assert store.last_query == "climate policy"      # NOT the critique prompt blob


def test_critique_only_sends_critique_schema(fake_provider_factory):
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"logical","description":"d"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c")
    agent.critique(_target(), rules="r")
    system = provider.calls[0]["messages"][0]["content"]
    # critique format present, answer format ("raw_answer") absent
    assert "critic_agent_id" in system
    assert "raw_answer" not in system
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/test_agent_critique.py -v`
Expected: 3 passed (implementation already exists from Task 8)

- [ ] **Step 3: Commit**

```bash
git add tests/test_agent_critique.py
git commit -m "test: verify critique uses single schema and topic-scoped RAG"
```

---

## Task 10: inference.infer() with typed error policy

**Files:**
- Modify: `amar/core/inference.py`
- Test: `tests/test_inference.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_inference.py
from amar.core.agent import Agent
from amar.core.inference import infer, InferenceResults


def test_infer_collects_answers(fake_provider_factory):
    a = Agent(prompt="p", provider=fake_provider_factory(
        ['{"agent_id":"a","raw_answer":"AA","confidence":0.7}']), name="a")
    b = Agent(prompt="p", provider=fake_provider_factory(
        ['{"agent_id":"b","raw_answer":"BB","confidence":0.6}']), name="b")

    results = infer([a, b], "Q")

    assert isinstance(results, InferenceResults)
    assert results["a"].raw_answer == "AA"
    assert results["b"].confidence == 0.6


def test_infer_records_typed_failure_not_ghost(fake_provider_factory):
    from amar.providers.base import ProviderError

    class BoomProvider:
        def complete(self, *a, **k):
            raise ProviderError("down")

    a = Agent(prompt="p", provider=BoomProvider(), name="a")
    results = infer([a], "Q")

    assert results["a"].failed is True          # explicit, not confidence=0.0 ghost
    assert results["a"].confidence == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_inference.py -v`
Expected: FAIL — `infer` signature/`AgentAnswer.failed` mismatch

- [ ] **Step 3: Add `failed` flag to `AgentAnswer` in `amar/io/schemas.py`**

Add this field to the `AgentAnswer` model (after `reasoning`):

```python
    failed: bool = Field(
        default=False,
        description="True if this result represents a provider/parse failure",
    )
```

- [ ] **Step 4: Rewrite `amar/core/inference.py`**

```python
"""Synchronous inference over a list of agents. (Async deferred to Phase 1.)"""

from typing import Union
from dataclasses import dataclass, field

from amar.io.schemas import AgentAnswer
from amar.providers.base import ProviderError
from amar.observability.logging import get_logger

logger = get_logger("inference")


@dataclass
class InferenceResults:
    query: str
    results: list[AgentAnswer] = field(default_factory=list)

    def __getitem__(self, key: Union[int, str]) -> AgentAnswer:
        if isinstance(key, int):
            return self.results[key]
        for r in self.results:
            if r.agent_id == key:
                return r
        raise KeyError(f"No result for agent '{key}'")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def best(self) -> AgentAnswer:
        live = [r for r in self.results if not r.failed]
        if not live:
            raise ValueError("No successful results")
        return max(live, key=lambda r: r.confidence)


def infer(agents: list, query: str, context: str = "", *, seed=None) -> InferenceResults:
    out = InferenceResults(query=query)
    for agent in agents:
        try:
            out.results.append(agent.answer(query, context=context, seed=seed))
        except ProviderError as e:
            logger.warning("[%s] provider failed: %s", agent.name, e)
            out.results.append(AgentAnswer(
                agent_id=agent.name, raw_answer=f"Error: {e}",
                confidence=0.0, failed=True,
            ))
    return out
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_inference.py -v`
Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add amar/core/inference.py amar/io/schemas.py tests/test_inference.py
git commit -m "refactor: infer() returns AgentAnswer with explicit failure flag"
```

---

## Task 11: Argument phase uses critique()

**Files:**
- Modify: `amar/core/argument.py`
- Test: covered via `tests/test_inference.py` extension

- [ ] **Step 1: Write the failing test (append to test_inference.py)**

```python
# tests/test_inference.py  (append)
def test_argument_phase_collects_critiques(fake_provider_factory):
    from amar.core.argument import run_argument
    from amar.core.inference import InferenceResults
    from amar.io.schemas import AgentAnswer

    prior = InferenceResults(query="Q", results=[
        AgentAnswer(agent_id="a", raw_answer="AA", confidence=0.7),
        AgentAnswer(agent_id="b", raw_answer="BB", confidence=0.6),
    ])
    from amar.core.agent import Agent
    a = Agent(prompt="p", provider=fake_provider_factory([
        '{"critic_agent_id":"a","target_agent_id":"b","issue_type":"logical","description":"d1"}'
    ]), name="a")
    b = Agent(prompt="p", provider=fake_provider_factory([
        '{"critic_agent_id":"b","target_agent_id":"a","issue_type":"factual","description":"d2"}'
    ]), name="b")

    critiques = run_argument([a, b], prior, rules="Critique.")

    assert len(critiques) == 2           # each critiques the other once
    pairs = {(c.critic_agent_id, c.target_agent_id) for c in critiques}
    assert pairs == {("a", "b"), ("b", "a")}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_inference.py::test_argument_phase_collects_critiques -v`
Expected: FAIL — `run_argument` not defined

- [ ] **Step 3: Rewrite `amar/core/argument.py`**

```python
"""Structured adversarial argument phase. Each agent critiques the others."""

from amar.io.schemas import Critique
from amar.core.inference import InferenceResults
from amar.providers.base import ProviderError
from amar.observability.logging import get_logger

logger = get_logger("argument")

DEFAULT_RULES = (
    "Analyze the answer critically. Identify logical issues, factual problems, "
    "or missing considerations. Be specific and provide evidence."
)


def run_argument(agents: list, prior: InferenceResults, rules: str = DEFAULT_RULES,
                 *, topic: str = "", seed=None) -> list[Critique]:
    """Each agent critiques every OTHER agent's answer. Returns flat critique list."""
    by_name = {a.name: a for a in agents}
    critiques: list[Critique] = []
    for agent in agents:
        for target in prior:
            if target.agent_id == agent.name or target.failed:
                continue
            try:
                critiques.append(
                    agent.critique(target, rules, topic=topic or prior.query, seed=seed)
                )
            except ProviderError as e:
                logger.warning("[%s] critique failed: %s", agent.name, e)
    return critiques
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_inference.py -v`
Expected: all passed

- [ ] **Step 5: Commit**

```bash
git add amar/core/argument.py tests/test_inference.py
git commit -m "refactor: argument phase uses Agent.critique() with topic-scoped RAG"
```

---

## Task 12: Determinism test

**Files:**
- Test: `tests/test_determinism.py`

- [ ] **Step 1: Write the test**

```python
# tests/test_determinism.py
from amar.core.agent import Agent
from amar.core.inference import infer


def _make(fp):
    return Agent(prompt="p", provider=fp(
        ['{"agent_id":"a","raw_answer":"deterministic","confidence":0.9}']), name="a")


def test_same_seed_same_result(fake_provider_factory):
    r1 = infer([_make(fake_provider_factory)], "Q", seed=123)
    r2 = infer([_make(fake_provider_factory)], "Q", seed=123)
    assert r1["a"].raw_answer == r2["a"].raw_answer
    assert r1["a"].confidence == r2["a"].confidence


def test_seed_forwarded_to_provider(fake_provider_factory):
    fp = fake_provider_factory(['{"agent_id":"a","raw_answer":"x"}'])
    agent = Agent(prompt="p", provider=fp, name="a")
    infer([agent], "Q", seed=999)
    assert fp.calls[0]["seed"] == 999
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/test_determinism.py -v`
Expected: 2 passed

- [ ] **Step 3: Commit**

```bash
git add tests/test_determinism.py
git commit -m "test: verify seed determinism and forwarding"
```

---

## Task 13: Update main.py + README to new API

**Files:**
- Modify: `main.py`
- Modify: `README.md`

- [ ] **Step 1: Rewrite `main.py` to the new API**

Replace the imports and agent construction. Key changes: build a provider once, pass `provider=` to agents, call `infer()` then `run_argument()`. Full replacement:

```python
"""Adversarial Multi-Agent Reasoning — example pipeline (new amar API)."""

from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

PROVIDER = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

AGENTS = [
    Agent(prompt="You are a conservative, risk-averse analyst.", provider=PROVIDER, name="conservative"),
    Agent(prompt="You are an optimistic, growth-oriented strategist.", provider=PROVIDER, name="optimistic"),
    Agent(prompt="You are a senior technical architect.", provider=PROVIDER, name="technical"),
]

JUDGE = Agent(prompt="You are the final judge. Synthesize the best answer.",
              provider=PROVIDER, agenttype="judge", name="judge")


def main():
    query = ("Should a mid-size software company migrate from a monolith to "
             "microservices? Consider technical, business, organizational factors.")

    print("PHASE 1: Independent answers")
    answers = infer(AGENTS, query, seed=0)
    for r in answers:
        print(f"[{r.agent_id}] conf={r.confidence:.0%} failed={r.failed}: {r.raw_answer[:120]}")

    print("\nPHASE 2: Argument")
    critiques = run_argument(AGENTS, answers, seed=0)
    for c in critiques:
        print(f"[{c.critic_agent_id} -> {c.target_agent_id}] {c.severity.value}: {c.description[:100]}")

    print("\nPHASE 3: Judge")
    # Feed answers + critiques to the judge as context.
    context = "\n".join(
        [f"{r.agent_id}: {r.raw_answer}" for r in answers if not r.failed]
        + [f"CRITIQUE {c.critic_agent_id}->{c.target_agent_id}: {c.description}" for c in critiques]
    )
    verdict = JUDGE.answer(query, context=context, seed=0)
    print(f"\nFINAL (conf={verdict.confidence:.0%}):\n{verdict.raw_answer}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Update `README.md` import/usage section**

Replace the `from src.core import ...` Quick Start block with:

````markdown
```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

agents = [
    Agent(prompt="You are a conservative analyst.", provider=provider, name="cons"),
    Agent(prompt="You are an optimistic strategist.", provider=provider, name="opt"),
]

answers = infer(agents, "Should we migrate to microservices?", seed=0)
critiques = run_argument(agents, answers, seed=0)
print(answers.best().raw_answer)
```
````

Also update the Project Structure block: `src/` → `amar/`, add `providers/`, `io/`, `observability/`.

- [ ] **Step 3: Smoke-check imports (no network)**

Run: `python -c "import main"`
Expected: imports succeed, no error (does not call `main()`)

- [ ] **Step 4: Commit**

```bash
git add main.py README.md
git commit -m "docs: update example and README to new amar provider API"
```

---

## Task 14: Coverage gate

**Files:** none (verification)

- [ ] **Step 1: Run full suite with coverage**

Run: `pytest --cov=amar/core --cov=amar/io --cov=amar/providers --cov=amar/observability --cov-report=term-missing`
Expected: all tests pass; coverage ≥ 80% on the four targeted packages

- [ ] **Step 2: If below 80%, add tests for the uncovered lines reported**

Inspect the `term-missing` output, add focused tests for uncovered branches (e.g., memory injection path in `answer()`, `best()` raising when all failed).

- [ ] **Step 3: Commit**

```bash
git add tests/
git commit -m "test: reach 80%+ coverage on core/io/providers/observability"
```

---

## Acceptance criteria (from spec §8)

- [ ] `pip install -e .` works; `from amar.providers import OpenAIProvider` works from any CWD; no `sys.path` hacks remain in `amar/core/agent.py` or `main.py`.
- [ ] Obedient JSON model yields a populated `AgentAnswer` (Task 8 Step 1 regression passes).
- [ ] RAG search runs exactly once per `answer()`/`critique()` (Tasks 8, 9).
- [ ] `answer()` and `critique()` each send exactly one schema (Task 9 Step 1).
- [ ] No `print()` in new library code; failures typed + logged (Tasks 5, 6, 10, 11).
- [ ] `pytest` green; coverage ≥ 80% (Task 14).
- [ ] `main.py` + `README.md` reference new imports (Task 13).

---

## Self-review notes

- **Spec coverage:** §2.1 package (T1), §2.2 provider (T4–5), §2.3 structured I/O (T2–3), §2.4 agent refactor + RAG-once (T8–9), §2.5 observability (T6, applied in T8/10/11), §2.6 tests (T7–14). All covered.
- **Type consistency:** `AgentAnswer` fields (`agent_id`, `raw_answer`, `confidence`, `reasoning`, `sources`, `failed`) used identically across T8/T10/T12. `Critique` fields (`critic_agent_id`, `target_agent_id`, `issue_type`, `description`, `severity`, `suggested_fix`) consistent across T9/T11. `Completion(content, usage)` consistent T4/T5/T7. `infer(agents, query, context, *, seed)` and `run_argument(agents, prior, rules, *, topic, seed)` signatures stable.
- **Deferred (not gaps):** async (Phase 1), extra providers (Phase 1), strategies/aggregators (Phase 2), removal of old `llm.py` + advanced stack (Phase 1 audit).
```
