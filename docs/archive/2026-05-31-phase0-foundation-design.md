# Phase 0 — Foundation & Correctness — Design Spec

**Date:** 2026-05-31
**Parent plan:** `2026-05-31-complete-library-design.md`
**Primary goal:** D — Balanced general-purpose (clean core + extensible plugins)
**Status:** Archived. Implemented on `phase0-foundation`; remaining gaps are in [GAP_ANALYSIS.md](../GAP_ANALYSIS.md)

---

## 1. Purpose

Phase 0 makes the existing `src/core` engine **correct, reproducible, installable, and tested**, and lays the **plugin seams** (protocols) that goal D requires. No new user-facing features — this phase fixes what is broken and establishes the interfaces every later phase builds on.

It must be done first because every later phase (concurrency, strategies, data-gen) amplifies the current correctness bugs if left unfixed.

---

## 2. Scope

**In scope:**
1. Package skeleton — `pyproject.toml`, editable install, remove `sys.path` hacks.
2. Provider seam — `LLMProvider` protocol + one OpenAI-compatible implementation that returns **raw content** (no destructive pre-parsing).
3. Structured I/O — promote `src/schemas/models.py`; one `StructuredParser` that validates model output into Pydantic models; enable `response_format` JSON mode.
4. Agent refactor — split the overloaded `ask()` into explicit `answer()` and `critique()`; fix double RAG retrieval.
5. Observability baseline — structured `logging` replaces `print`; remove blanket `except Exception` swallowing.
6. Tests — `pytest` suite with a mocked deterministic provider; 80%+ coverage on core logic.

**Out of scope (later phases):** concurrency/async (Phase 1), extra providers (Phase 1), debate strategies & aggregators (Phase 2), data-gen wiring (Phase 3), eval (Phase 4), RAG rerank / summarizing memory / YAML config / streaming (Phase 5). Plugin *seams* are created now; concrete plugins beyond OpenAI + single-round are not.

---

## 3. The root fix (P0)

**Problem:** `LLM.infer` parses model output for `{"reasoning","final_response"}` while `Agent` asks for `{"answer","confidence","reasoning"}`. Obedient model → answer dropped.

**Fix:** the provider stops parsing domain JSON. It returns raw text + usage. A single `StructuredParser` converts raw text into a validated Pydantic model at the call site.

### Contracts

```python
# amar/providers/base.py
from typing import Protocol, Optional
from dataclasses import dataclass

@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage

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
# amar/providers/openai_provider.py
class OpenAIProvider:
    def __init__(self, model: str, base_url: str | None = None, api_key: str = "EMPTY"): ...
    def complete(self, messages, *, temperature=0.7, seed=None,
                 response_format=None, max_tokens=None) -> Completion:
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages,
            temperature=temperature, seed=seed,
            response_format=response_format, max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        u = resp.usage
        return Completion(
            content=msg.content or "",
            usage=Usage(u.prompt_tokens, u.completion_tokens) if u else Usage(),
        )
```

```python
# amar/io/parsing.py
from pydantic import BaseModel, ValidationError
import json, re

def parse_structured(content: str, schema: type[BaseModel]) -> BaseModel:
    """Parse model output into a validated schema. Tries strict JSON,
    then a fenced/embedded JSON object, then raises ParseError."""
    for candidate in _json_candidates(content):
        try:
            return schema.model_validate_json(candidate)
        except (ValidationError, ValueError):
            continue
    raise ParseError(f"Could not parse {schema.__name__} from output")
```

`_json_candidates` yields: the whole string, then the first `{...}` block found by regex. No silent empty-string fallback — a parse failure is an explicit `ParseError`, logged, and surfaced (not turned into a ghost `confidence=0.5` result).

---

## 4. Agent refactor

Replace the single overloaded `ask()` (which appended a fixed answer-format block and conflicted in the critique path) with two explicit methods:

```python
# amar/agents/agent.py
class Agent:
    def __init__(self, prompt, provider: LLMProvider, *, memory=None,
                 shared_memory=None, rag_store=None, rag_k=5,
                 agenttype="default", name=None): ...

    def answer(self, query: str, context: str = "", *, seed=None) -> AgentAnswer:
        """Independent answer. Builds messages, retrieves RAG ONCE,
        calls provider with response_format json, parses into AgentAnswer."""

    def critique(self, target: AgentAnswer, rules: str, *, seed=None) -> Critique:
        """Critique another agent's answer. Uses the Critique schema only —
        no answer-format block. RAG query (if any) uses the original topic,
        not the critique prompt blob."""
```

Key behavior changes:
- **RAG retrieved once** per call; sources captured from that single retrieval (fixes P0 double-retrieval).
- **One schema per call** — `answer()` uses `AgentAnswer`, `critique()` uses `Critique`. No conflicting format instructions.
- **Critique RAG uses the topic**, not the full critique prompt (fixes irrelevant-retrieval defect).
- Memory injection unchanged in behavior; still `store_in_memory=False` equivalent for critiques.

`infer()` (in `amar/orchestration/runner.py` for now, still synchronous in Phase 0) calls `agent.answer(...)` and assembles `InferenceResults`. The argument phase calls `agent.critique(...)`. Async parallelization is deferred to Phase 1 — Phase 0 keeps the loop sequential but correct.

---

## 5. Package & layout changes

- Rename `src/` → `amar/` (the importable package).
- Add `pyproject.toml` (build backend, deps from `requirements.txt`, `pytest`/`ruff`/`black` dev deps).
- Remove `sys.path.insert` hacks in `agent.py` and `main.py`; use real package imports (`from amar.providers import OpenAIProvider`).
- Move `src/schemas/models.py` → `amar/io/schemas.py` (it becomes the single schema source of truth).
- Update `main.py` example and `README.md` import paths in the same change.
- The duplicate advanced stack (`src/agents/`, `src/pipeline/`) is **not deleted in Phase 0** — it is left untouched and out of the import graph; its audit/removal is a Phase 1 task (D1 in parent plan).

---

## 6. Observability baseline

- Add `amar/observability/logging.py`: a module-level `get_logger(name)` returning a configured `logging.Logger`. Library does not configure root logging (no side effects on import); it emits under the `amar` namespace.
- Replace all `print(...)` warnings/progress with logger calls (`logger.warning`, `logger.info`).
- Remove blanket `except Exception: print(...)`. Where an LLM call can fail, raise a typed error (`ProviderError`) and let `infer()` decide policy; record failures explicitly rather than emitting `confidence=0.0` ghosts that callers cannot distinguish from real low-confidence answers.

(Full tracing + token/cost accounting is Phase 1; Phase 0 only establishes logging + the `Usage` data carried by `Completion`.)

---

## 7. Testing plan

Framework: `pytest` (+ `pytest-cov`). All tests use a **`FakeProvider`** implementing `LLMProvider` that returns canned content deterministically — no network.

Required tests (behavior-first):
1. **Regression for P0:** obedient JSON output → `AgentAnswer` is fully populated (answer + confidence + reasoning). This test would fail against current code.
2. **Parser:** strict JSON, embedded JSON in prose, fenced code block, and unparseable input → `ParseError`.
3. **RAG retrieved once:** spy/fake store counts `search` calls == 1 per `answer()`.
4. **Critique path:** uses `Critique` schema only; RAG query equals the topic, not the critique blob.
5. **Provider passthrough:** `complete()` forwards `temperature`/`seed`/`response_format`; returns raw content + usage.
6. **Determinism:** same seed + `FakeProvider` → identical results.
7. **Error policy:** provider raises → `infer()` records a typed failure, not a silent ghost result.

Coverage target: **80%+** on `amar/agents`, `amar/io`, `amar/providers`, `amar/orchestration`.

---

## 8. Acceptance criteria

- [ ] `pip install -e .` works; `from amar.providers import OpenAIProvider` works from any CWD; no `sys.path` hacks remain.
- [ ] An obedient JSON model yields a populated `AgentAnswer` (P0 regression test passes).
- [ ] RAG search runs exactly once per `answer()` / `critique()` call.
- [ ] `answer()` and `critique()` each send exactly one schema; no conflicting format blocks.
- [ ] No `print()` in library code; failures are typed and logged, not swallowed.
- [ ] `pytest` green; coverage ≥ 80% on the modules listed in §7.
- [ ] `main.py` and `README.md` run/reference the new import paths.

---

## 9. Risks (Phase 0 specific)

| Risk | Mitigation |
|------|------------|
| Rename + import churn breaks examples | Update `main.py`/`README` in the same change; tests guard behavior |
| Local model ignores `response_format` | Parser tolerates prose-embedded JSON; `ParseError` is explicit, not silent |
| Hidden consumers of the old `ask()` signature | Grep + keep a thin deprecated `ask()` shim that delegates to `answer()` for one release |
| Schema too strict for messy local-model output | Keep schema fields lenient (defaults), validate types not content |

---

## 10. Out-of-scope confirmation

Concurrency, extra providers, debate/MoA strategies, vote/self-consistency aggregators, data-gen wiring, eval harness, RAG rerank, summarizing memory, YAML config, and streaming are **explicitly deferred** to Phases 1–5. Phase 0 ships only the seams plus the OpenAI provider and the corrected single-round path.

---

## 11. Next step

On approval, transition to the `writing-plans` skill to break Phase 0 into bite-sized, test-first implementation tasks with exact file paths and code.
