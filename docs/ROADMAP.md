# Roadmap

Date: 2026-12-24. Status: **proposal, not yet approved.** IDs such as C1 refer to
[GAP_ANALYSIS.md](GAP_ANALYSIS.md).

## Proposed direction

> **AMAR is a library for adversarial reasoning whose critiques can be checked and whose benefit is
> measured against an equal token budget.**

Many projects run agents in a debate. Research shows that simply doing so often fails to beat sampling
one model several times. Two features would make AMAR different:

- **Accountable critiques.** Each critique quotes what it attacks and ends with a recorded outcome:
  accepted, rejected or unresolved. A verdict can be traced to the objections that changed it.
- **Honest comparison.** Every protocol can be run beside a same-budget baseline with one command, and
  the report shows when debate loses.

The rest of the library stays small: no general agent framework, tool use or workflow engine.

## Order of work

Each phase ships on its own. Phase 4 depends on what Phase 3 measures.

### Phase 1: Make the current loop correct

Fixes C1-C10, P3, P4 and P8. Each fix starts with a failing test.

- Send critics the question, reasoning and assumptions.
- Let a critic return a list of issues, including an empty list. Record a parse failure as a failure,
  never as a critique.
- Separate what the model writes from what the library owns. The model fills a small draft schema; the
  library adds `agent_id`, `sources` and `failed`.
- Accept harmless variations such as enum casing. On a parse failure, retry once with the error shown.
- Take a memory snapshot before the independent phase and write results after it.
- Reject duplicate agent names.
- Store index metadata as JSON, and rebuild rather than append.

**Done when** every C-item has a regression test, and RAG coverage is at least 80%.

### Phase 2: Complete the adversarial loop

Closes A1, A2, A4, A5, E2, E3, P1, P2 and P5.

- Add `Judge.decide()`, which returns a `Verdict` with an outcome for every critique.
- Add a revision step: an agent accepts or rebuts each critique, and changes its answer only when it
  accepts one.
- Check that each critique's quote appears in the target answer, and flag those that do not.
- Add one entry point, sketched below, that returns a full trace: prompts, raw outputs, tokens, latency.
- Run calls in a bounded thread pool, with results in a fixed order.
- Add per-agent temperature and max tokens, plus a run-level budget that stops cleanly.
- Move retrieved text and peer answers out of the system message, marked as untrusted data.

```python
# Proposed API. It does not exist yet.
debate = Debate(agents=agents, judge=judge, rounds=1, budget=Budget(max_tokens=20_000))
run = debate.run("Should we migrate to microservices?")

run.verdict.final_answer
run.verdict.rulings      # accepted / rejected / unresolved, per critique
run.usage.total_tokens
run.save("run.json")
```

**Done when** the example uses only this API, and a saved trace accounts for every call and token.

### Phase 3: Measure it

Closes A3, E1 and E4.

- Baselines: single answer, self-consistency at the same token budget, and majority vote over the
  agents' initial answers.
- Start with two public benchmarks, one for maths and one for knowledge (for example GSM-Hard and
  MMLU-Pro), downloaded at run time and never committed.
- Report accuracy with confidence intervals, tokens per question, and **answer flips** in both
  directions: wrong to right, and right to wrong.
- Also report how often a correct initial answer was lost, and how often accepted critiques were valid.

[PACE](https://arxiv.org/abs/2611.17610) publishes a checklist and tools for this kind of comparison, and
should be evaluated before writing our own.

**Decision gate.** Compare the Phase 2 protocol with equal-budget self-consistency. If it does not win,
publish that result and use the flip data to choose Phase 4 work. Do not add protocols on intuition.

### Phase 4: Add the protocols with evidence behind them

Add one at a time, and keep only those that improve Phase 3 results.

| Idea | Reason | Cost |
|---|---|---|
| Different models per agent | Reported to help consistently ([source](https://arxiv.org/abs/2502.08788)). Already possible through per-agent providers; needs presets and tests. | Low |
| Hide agent names from critics and judge | Reduces identity bias ([source](https://arxiv.org/abs/2510.07517)). Closes A6. | Low |
| Critique only some peers | Comparable quality at lower cost ([source](https://arxiv.org/abs/2406.11776)). | Low |
| Diverse initial answers and calibrated confidence | Reported to beat plain debate and majority vote ([source](https://arxiv.org/abs/2601.19921)). | Medium |
| Weaker judge, better-informed debaters | The setting with strong positive evidence ([source](https://arxiv.org/abs/2402.06782)). Fits agents with separate document stores. | Medium |
| Debate only when agents disagree | Saves tokens, but misses unanimous wrong answers; the measured gain was not statistically significant ([source](https://arxiv.org/abs/2605.09618)). | Medium |

### Phase 5: Release and extend

Closes P6, P7, P9 and P10, and R2 and R3.

- Move retrieval to an optional `[rag]` extra, and replace PyPDF2 with `pypdf`.
- Choose a distribution name, add a license, publish typed packages, and document the API.
- Add a native Anthropic provider if someone needs features the compatible endpoint lacks.
- Export traces as training data. This replaces the removed `cot` and `sft_generator` code, without
  tying the library to a dataset.

CI is cheap and should be added at the start of Phase 1.

## Ideas to recover from the old code

The deleted code is in git at commit `5a1e5d8`. Reimplement these on the new API rather than restoring
the files:

| Idea | Old location |
|---|---|
| Logical, factual and completeness critics, allowed to return no issues | `src/agents/critic_agent.py`, `src/prompts/templates.py` |
| Judge prompt that accepts or rejects each critique | `src/agents/evaluator_agent.py` |
| Critique de-duplication and severity ordering | `src/pipeline/argument_layer.py` |
| Reasoning by contradiction and by elimination, as a source of diversity | `sft_generator/strategies.py` |
| Keeping only traces that match a known answer | `sft_generator/majority_voting.py` |

## Not planned

YAML configuration, streaming, a docs site, summarising memory, retrieval reranking and tournament
debate are deferred until a user or a Phase 3 result calls for them.

## Decisions needed

1. **Direction.** Adopt the narrower identity above, or keep "balanced general-purpose"?
   Recommended: the narrower one.
2. **PDFs in public history (R1).** Rewriting history removes them from the branches but changes every
   commit ID and requires a force-push. Recommended: do it soon, while there are few commits.
3. **License (R2).** `pyproject.toml` already says MIT. Confirm before a `LICENSE` file is added.
4. **Evaluation budget.** Which models, and how much spend, for Phase 3?
