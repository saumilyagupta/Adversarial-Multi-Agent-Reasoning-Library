# Roadmap

Updated: 2026-12-24. Direction approved by the maintainer. IDs such as C1 refer to
[GAP_ANALYSIS.md](GAP_ANALYSIS.md).

## Direction

> **AMAR is a library for adversarial reasoning whose critiques can be checked and whose benefit is
> measured against an equal token budget.**

It is not a general agent framework. A feature belongs here only if it makes a debate more accountable,
or makes its benefit easier to measure.

| In scope | Out of scope |
|---|---|
| Answer, critique, revise and judge protocols | General workflow graphs, tool-using agents |
| Checkable critiques, rulings and traces | Chat interfaces, hosted services |
| Same-budget baselines and evaluation | Datasets or prompts for one industry |
| Thin model providers, simple retrieval | A full retrieval framework |

## Status

| Phase | State |
|---|---|
| 1. Make the loop correct | **Done** |
| 2. Complete the loop | **Done** |
| 3. Measure it | **Next** |
| 4. Add protocols with evidence behind them | Depends on Phase 3 |
| 5. Release | Partly done: optional `[rag]` extra, CI workflow |

"Done" means tested with fake models. No debate has yet been run against a real model with this version.

## Phase 3: Measure it

The question: **at the same token cost, does an AMAR debate beat asking one model several times?**

1. **Smoke test on real models.** Before measuring anything, check how often replies parse, how often
   critics report no issues, how often quotes are found, and how often agents accept critiques. Tune
   prompts on questions kept out of the evaluation.
2. **Baselines** that share the same `CallLog` and budget:
   - one answer
   - self-consistency: sample one agent until it has used the debate's tokens, then take the majority
   - majority vote over the debate's own initial answers, which costs nothing extra to compute
3. **Benchmarks.** One for maths and one for knowledge (for example GSM-Hard and MMLU-Pro), downloaded at
   run time and never committed.
4. **Report**
   - accuracy with paired confidence intervals, and tokens per question
   - answer flips: wrong to right, and right to wrong
   - correct initial answers lost by the final verdict
   - for critiques of known-wrong and known-right answers, how often each was accepted

[PACE](https://arxiv.org/abs/2611.17610) publishes a checklist and tools for this kind of comparison;
evaluate it before writing our own.

**Decision gate.** Choose the question count, models and success threshold before the run. If the debate
does not beat self-consistency, publish that and let the flip data decide what to try in Phase 4.

**Needs from the maintainer:** which models to use, and a spending limit.

## Phase 4: Protocols with evidence behind them

Add one at a time, and keep only what improves Phase 3 results.

| Idea | Reason | Cost |
|---|---|---|
| Presets that mix models | Reported to help consistently ([source](https://arxiv.org/abs/2502.08788)). Possible today with per-agent providers. | Low |
| Critique only some peers | Comparable quality at lower cost ([source](https://arxiv.org/abs/2406.11776)) | Low |
| Switch for hiding identities | Hidden by default since Phase 2 ([source](https://arxiv.org/abs/2510.07517)); a switch would let us measure the effect | Low |
| Diverse first answers, calibrated confidence | Reported to beat plain debate and majority vote ([source](https://arxiv.org/abs/2601.19921)) | Medium |
| Weaker judge, better-informed debaters | The setting with strong positive evidence ([source](https://arxiv.org/abs/2402.06782)) | Medium |
| Show critics earlier rebuttals | Would stop repeated points in later rounds | Low |
| Debate only when agents disagree | Saves tokens but misses unanimous errors; the measured gain was not significant ([source](https://arxiv.org/abs/2605.09618)) | Medium |

## Phase 5: Release

- Choose a distribution name, since `amar` is taken on PyPI.
- Choose a license. MIT was ruled out, and none is set. Until one is chosen, others may not reuse the
  code, so decide this before inviting users or contributors.
- Clear the 15 current mypy findings, then ship type information. Keep a versioned changelog.
- Export traces as training data, independent of any dataset.

## Ideas still to recover from the old code

The deleted code is in git at commit `00b446c`. Specialist critics and the ruling-based judge have been
rebuilt. Remaining:

| Idea | Old location |
|---|---|
| Merging duplicate critiques | `src/pipeline/argument_layer.py` |
| Reasoning by contradiction and by elimination, as a source of diversity | `sft_generator/strategies.py` |
| Keeping only traces that match a known answer | `sft_generator/majority_voting.py` |

## Not planned

YAML configuration, streaming, a docs site, summarising memory, retrieval reranking and tournament debate
are deferred until a user or a Phase 3 result calls for them.
