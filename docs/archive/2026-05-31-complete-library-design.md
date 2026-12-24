# Adversarial Multi-Agent Reasoning Library — Complete Library Design Plan

**Date:** 2026-05-31
**Status:** Draft for review (brainstorming output — NOT yet approved for implementation)
**Scope target:** `src/core` stack as the foundation, growing into a full library
**Primary goal:** D — Balanced general-purpose (clean core + extensible plugins) — see §3

---

## 0. How to read this document

This is a **planning/design document**, not an implementation. It describes:

1. Where the codebase is today and what is broken.
2. What "complete library" should mean (the feature surface).
3. The target architecture and how each subsystem is implemented.
4. A **sequenced, phased roadmap** (what to build, in what order, and why).
5. **Pros and cons** for every major design decision so the choices are explicit.

An open decision (the library's *primary goal*) still needs your confirmation — see §3. The roadmap below assumes the **recommended default** and flags where a different goal would re-order priorities.

---

## 1. Current state assessment

### 1.1 What exists

| Module | Purpose | State |
|--------|---------|-------|
| `src/core/agent.py` | Agent: prompt + memory + RAG + dynamic prompt | Works, but I/O contract broken (see 1.2) |
| `src/core/inference.py` | `infer()` over agents, result dataclasses | Sequential only |
| `src/core/argument.py` | Cross-agent critique phase | Single round; format conflict |
| `src/core/memory.py` | Private + shared conversation memory | OK |
| `src/llm/llm.py` | OpenAI-compatible client wrapper | Pre-parses JSON destructively (root bug) |
| `src/RAG/*` | Loader, chunker, embedder, FAISS store | OK; basic retrieval |
| `src/schemas/models.py` | Pydantic `AgentAnswer` / `Critique` / `Verdict` | **Defined but unused by core** |
| `src/agents/*`, `src/pipeline/*` | Second, "advanced" agent stack | Parallel/overlapping with core |
| `src/cot/*`, `sft_generator/*` | CoT capture + SFT dataset export | Present, depends on core correctness |

### 1.2 Known defects (from code review)

- **P0 — JSON contract mismatch.** `LLM.infer` parses model output looking for `{"reasoning","final_response"}`, while `Agent` instructs the model to return `{"answer","confidence","reasoning"}`. When the model *obeys*, the answer is silently dropped (`content=""`). The system only works when the model *disobeys* its format instruction. Root cause: the LLM wrapper pre-parses JSON and mangles structure before the agent sees it.
- **P0 — Double RAG retrieval.** `Agent.ask()` runs embedding + FAISS search twice per call (once to build the prompt, once to collect `sources`).
- **P0 — Critique-path format conflict.** The argument phase appends the answer-format JSON block *and* a critique-format JSON block in one call, producing two contradictory schemas; the result is double-unwrapped.
- **P1 — No concurrency.** Agents run in a sequential loop. The argument phase issues `N·(N−1)` serial LLM calls — O(N²) wall-clock.
- **P1 — No determinism controls.** No `temperature`, `seed`, or `response_format` on the API call — fatal for reproducible dataset generation.
- **P2 — Not a real package.** `sys.path.insert` hacks; imports break by working directory; no `pyproject.toml`.
- **P2 — `print`-based error swallowing; pickle store; zero tests for core.**

### 1.3 Structural problem

Two parallel stacks (`src/core` vs `src/agents`+`src/pipeline`) implement the same concept, and a rich Pydantic schema layer sits unused. **Decision: consolidate on `src/core` as the single engine, fold useful ideas from the advanced stack into it, retire the duplicate.**

---

## 2. What "complete" means — the feature surface

A complete adversarial multi-agent reasoning library has these subsystems:

1. **Reasoning engine** — agents, independent inference, structured argument, judge synthesis.
2. **Orchestration strategies** — single-round, N-round debate (revise after critique), mixture-of-agents, tournament, society-of-minds.
3. **Aggregation** — judge synthesis, majority vote, self-consistency (k-samples), confidence-weighted, ranked-choice.
4. **Provider layer** — OpenAI, Anthropic, local/vLLM; per-agent model routing; retry/backoff.
5. **Structured I/O** — schema-constrained outputs via Pydantic + `response_format`/Instructor.
6. **RAG** — loaders, chunkers, embedders, vector stores; reranking and hybrid search as extensions.
7. **Memory** — private/shared; summarization and vector memory as extensions.
8. **Infrastructure** — async execution, logging/tracing, token/cost accounting, run persistence.
9. **Data generation** — CoT/SFT trace capture and export (JSONL/JSON/Parquet).
10. **Evaluation harness** — benchmark debate quality and strategy ablations.
11. **Packaging** — installable package, test suite, CI, docs.

This is too large for one implementation pass. It must be **decomposed and sequenced** (§5).

---

## 3. Primary goal — DECIDED: D (Balanced general-purpose)

**Chosen: D — Balanced general-purpose library.** Optimize for a clean, reliable core with extensible plugins (providers, strategies, aggregators, memory, RAG). Serves data-gen (A), production (B), and research (C) use cases through composition rather than privileging one.

| Option | Goal | Optimize for |
|--------|------|--------------|
| A | SFT/CoT data factory | reproducibility, throughput, export, run persistence |
| B | Production reasoning API | reliability, latency, provider flexibility, cost |
| C | Research framework | pluggable strategies, eval harness, metrics |
| **D ✅** | **Balanced general-purpose** | **clean core + extensible plugins** |

**Implications of D:**
- Phase order stays the default 0 → 1 → 2 → 3 → 4 → 5 (no goal-specific re-ordering).
- Extensibility is a first-class requirement, not an afterthought: every subsystem (provider, strategy, aggregator, memory, store) sits behind a protocol so users can swap implementations without touching the engine.
- No single use case is allowed to leak assumptions into the core. Data-gen, production, and research features all live as opt-in layers on top of the same engine.
- YAGNI still applies per-phase: build the plugin *seams* early, but only ship the concrete plugins each phase actually needs.

---

## 4. Target architecture

```
amar/                              # installable package (rename from src/)
├── providers/                     # LLM provider abstraction
│   ├── base.py                    # LLMProvider protocol: complete(messages, **opts) -> Completion
│   ├── openai_provider.py         # OpenAI-compatible (vLLM, etc.)
│   └── anthropic_provider.py
├── io/
│   ├── schemas.py                 # Pydantic models (promote src/schemas/models.py)
│   └── parsing.py                 # one robust structured-output parser
├── agents/
│   └── agent.py                   # single Agent (prompt, provider, memory, rag, schema)
├── memory/
│   ├── base.py                    # Memory protocol
│   ├── conversation.py            # private + shared (current behavior)
│   └── summarizing.py             # (extension) summarize-on-overflow
├── rag/                           # current src/RAG, cleaned
│   ├── loader.py  chunker.py  embedder.py  store.py
│   └── rerank.py                  # (extension)
├── orchestration/
│   ├── runner.py                  # async fan-out over agents
│   ├── argument.py                # critique phase
│   └── strategies/
│       ├── single_round.py
│       ├── debate.py              # N-round, agents revise
│       ├── mixture_of_agents.py   # (extension)
│       └── tournament.py          # (extension)
├── aggregation/
│   ├── judge.py  majority_vote.py  self_consistency.py  confidence_weighted.py
├── observability/
│   ├── logging.py                 # structured logging (replaces print)
│   ├── tracing.py                 # per-run trace tree
│   └── usage.py                   # token + cost accounting
├── datagen/                       # promote cot/ + sft_generator/
│   ├── collector.py  formatter.py  exporter.py
├── eval/                          # (later) strategy benchmarking
└── config.py                      # declarative run config (dataclass / optional YAML)
```

### 4.1 Key interfaces (the contracts)

- **`LLMProvider.complete(messages, *, temperature, seed, response_format, max_tokens) -> Completion`**
  `Completion` carries `content: str` and `usage: Usage`. The provider does **not** parse domain JSON — it returns raw content. *Single responsibility: talk to the model.*
- **`StructuredParser.parse(content, schema: type[BaseModel]) -> BaseModel`**
  One place that turns model output into validated objects. Fixes the P0 contract bug permanently.
- **`Agent.answer(query, context) -> AgentAnswer`** and **`Agent.critique(target, rules) -> Critique`**
  Two explicit methods instead of one overloaded `ask()` with conflicting format blocks.
- **`Strategy.run(agents, query, judge) -> Verdict`**
  Strategies are pluggable; the engine doesn't hardcode single-round.
- **`Aggregator.aggregate(results) -> Verdict`**
  Swap judge / vote / self-consistency without touching the engine.

### 4.2 Data flow (debate strategy example)

```
query
  → Runner.fan_out(agents, query)            # async, parallel  → [AgentAnswer]
  → ArgumentPhase(agents, answers, rules)    # async, parallel  → [Critique]
  → (revise) Runner.fan_out(agents, query+critiques)  # N-round loop
  → Aggregator.aggregate(answers, critiques) # judge OR vote    → Verdict
  → Tracer records every step                # observability
  → (optional) Collector captures CoT trace  → Exporter → JSONL/Parquet
```

---

## 5. Phased roadmap (sequenced sub-projects)

Each phase is independently shippable and gets its own spec → plan → implementation cycle. Dependencies are strict top-to-bottom.

### Phase 0 — Foundation & correctness (must be first)
- Package skeleton: `pyproject.toml`, rename `src/` → `amar/`, remove `sys.path` hacks.
- Fix P0 JSON contract: provider returns raw content; one `StructuredParser` + Pydantic schemas; `response_format` json mode.
- Fix double RAG retrieval; split `ask()` into `answer()` / `critique()`.
- Structured logging; remove `print` + blanket `except`.
- `pytest` suite with mocked provider; cover parse + chain logic. Target 80%.

**Pros:** unblocks everything; makes existing features actually work; reproducible.
**Cons:** no new user-visible features yet; touches almost every file (one-time churn).

### Phase 1 — Concurrency & providers
- Async/threaded `Runner`; argument phase parallelized (O(N²) serial → ~O(1) rounds).
- `LLMProvider` protocol + OpenAI and Anthropic implementations; per-agent model routing.
- Retry/backoff, timeout, token/cost accounting.

**Pros:** large wall-clock win; multi-model debate; production-ready calls.
**Cons:** concurrency adds complexity (rate limits, thread-safe agent IDs, error aggregation).

### Phase 2 — Orchestration strategies & aggregation
- `Strategy` plugin interface; ship `single_round` + `debate` (N-round revise).
- `Aggregator` plugin; ship `judge`, `majority_vote`, `self_consistency`.

**Pros:** the actual research value; moves above the 2023 single-round baseline.
**Cons:** strategy/aggregator combinations expand the test matrix.

### Phase 3 — Data generation (if goal A/B)
- Promote `cot/` + `sft_generator/` onto the fixed core; trace → JSONL/JSON/Parquet.
- Run persistence + resumability; deterministic seeds end-to-end.

**Pros:** turns the library into a dataset factory; high practical payoff.
**Cons:** depends on Phase 0–2 being solid; export schema design needs care.

### Phase 4 — Evaluation harness (if goal C, promote earlier)
- Benchmark runner; metrics (agreement, accuracy on labeled sets, calibration); strategy ablations.

**Pros:** enables claims vs SOTA; guards against regressions.
**Cons:** needs labeled datasets and metric definitions; larger effort.

### Phase 5 — Extensions & polish
- RAG rerank/hybrid; summarizing/vector memory; streaming; optional YAML config; docs site; CI.

**Pros:** rounds out "complete"; quality-of-life.
**Cons:** YAGNI risk — build only what real use demands.

---

## 6. Major design decisions — pros & cons

### D1. Consolidate on `src/core`, retire `src/agents`+`pipeline`
- **Pro:** one engine to reason about and test; removes duplication; smaller surface.
- **Con:** must port any unique ideas from the advanced stack first or lose them.
- **Decision:** consolidate; audit the advanced stack for ideas worth porting before deleting.

### D2. Provider returns raw content; parsing lives in one parser
- **Pro:** kills the P0 bug class; single place to harden; provider stays simple.
- **Con:** every caller must parse explicitly (slightly more code at call sites).
- **Decision:** adopt. Correctness outweighs the minor verbosity.

### D3. Use Pydantic + `response_format` for structured output (vs regex scraping / Instructor)
- **Pro (Pydantic + json mode):** validation at the boundary; schemas already written; minimal deps.
- **Pro (Instructor):** automatic retries on schema failure, cleaner ergonomics.
- **Con (Instructor):** extra dependency; another abstraction to learn.
- **Con (regex, current):** brittle, the source of current bugs.
- **Decision:** Pydantic + native `response_format` first; consider Instructor only if retry ergonomics become painful.

### D4. Async vs thread pool for concurrency
- **Pro (async):** scales to many agents cheaply; idiomatic for I/O-bound LLM calls.
- **Con (async):** colors the API; harder for sync users; SDK must support async.
- **Pro (threads):** drop-in over the existing sync API; simplest migration.
- **Con (threads):** GIL fine for I/O, but heavier per task; less elegant at high N.
- **Decision:** thread pool in Phase 1 (low migration cost), expose async runner later if needed.

### D5. Plugin strategies/aggregators vs hardcoded pipeline
- **Pro:** extensible; research-friendly; clean separation.
- **Con:** indirection; more interfaces to maintain.
- **Decision:** plugins — this is the core extensibility the library needs.

### D6. Rename `src/` → `amar/` and ship a real package
- **Pro:** importable anywhere; no path hacks; publishable.
- **Con:** breaks current import paths and the README examples (one-time fix).
- **Decision:** do it in Phase 0 while churn is already high.

---

## 7. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Scope creep ("all features") | Strict phasing; YAGNI; each phase shippable alone |
| Phase 0 churn breaks examples | Update README + examples in the same PR; tests guard behavior |
| Concurrency rate-limit errors | Bounded worker pool + retry/backoff + per-provider limits |
| Provider API drift | Thin provider layer isolates SDK changes |
| Determinism not truly reproducible (model nondeterminism) | seed + temperature=0 + record full request/response in trace |
| Test matrix explosion (strategy × aggregator × provider) | Mock provider; test strategies against a fake deterministic model |

---

## 8. Success criteria

- **Phase 0 done:** an obedient JSON model produces a populated `AgentAnswer`; RAG search runs once per call; 80%+ test coverage on core; `pip install -e .` works with no path hacks.
- **Phase 1 done:** 4-agent argument phase wall-clock drops from sequential (~N²·latency) to ~rounds·latency; OpenAI + Anthropic both pass the same test suite.
- **Phase 2 done:** swap `single_round` ↔ `debate` and `judge` ↔ `majority_vote` via config with no engine edits.
- **Phase 3 done:** generate a reproducible CoT dataset (same seed → same output) exported to JSONL + Parquet.

---

## 9. Next step

Confirm the **primary goal** (§3 — recommended A+B hybrid). On confirmation, the first spec to write in detail is **Phase 0 (Foundation & correctness)**, which then transitions to the `writing-plans` skill for a task-level implementation plan.
