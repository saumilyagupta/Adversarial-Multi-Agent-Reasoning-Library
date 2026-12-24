# Gap analysis

Date: 2026-12-24. Base: `phase0-foundation` at `eb283c0`.

**Summary.** Phase 0 fixed the original parsing bug and left a clean base. The adversarial part, which
is the point of the project, is still the weakest: critics never see the question, cannot report "no
problem found", and nothing revises an answer afterwards. There is also no way to measure whether a
debate helped. Fix those before adding features.

**How gaps were confirmed.** *Ran* means a throwaway script with a fake provider or embedder
reproduced the behaviour. *Read* means it follows directly from the code. No live model was called.
The 106 existing tests pass, so none of these defects is covered by a test.

## 1. Correctness defects

| ID | Defect | Effect | Confirmed |
|---|---|---|---|
| **C1** | `Agent.critique()` never sends the original question. `topic` is used only as the retrieval query. The target's reasoning and assumptions are also omitted. | A critic cannot tell whether an answer addresses the question. | Ran |
| **C2** | A critique that fails to parse becomes a real `completeness` / `medium` critique containing the raw text. | "I found no issues with this answer." is recorded as a medium-severity flaw. | Ran |
| **C3** | The critique format demands exactly one issue. There is no way to report none, or several. | Critics must invent a flaw in a good answer, which can push the judge away from it. | Read |
| **C4** | Parsing rejects recoverable output: missing `agent_id` (which the library overwrites anyway), `confidence: 85`, `"Logical"` instead of `"logical"`, or braces in the text before the JSON. | Good answers are marked failed and excluded from critique. | Ran |
| **C5** | With `SharedMemory`, `infer()` shows agent 1's answer to agent 2. | Breaks the "independence before interaction" principle; the result depends on agent order. | Ran |
| **C6** | Answers that failed to parse are still written to memory. | Malformed output contaminates later prompts. | Ran |
| **C7** | The model can set library-owned fields. Output containing `"failed": true` marks a valid answer as failed. | Model output controls pipeline state. | Ran |
| **C8** | Duplicate agent names are accepted. | Two agents with the same name skip each other: zero critiques, no warning. | Ran |
| **C9** | An API response with no choices raises `IndexError`, not `ProviderError`. | Bypasses the failure handling in `infer()` and crashes the run. | Ran |
| **C10** | A provider failure in a direct `judge.answer()` call raises, while `infer()` returns a failed result. | The last step can discard all the paid work before it. | Ran |

## 2. Missing parts of the core idea

| ID | Gap | Detail |
|---|---|---|
| **A1** | No judge in the library | Callers build the judge's input by hand. `Verdict` and `CritiquePacket` exist but nothing produces them, so there is no record of which critiques were accepted. `agenttype="judge"` changes nothing except `repr()`. |
| **A2** | No revision or rounds | Agents never respond to critiques. This is one round of review, not a debate. |
| **A3** | No aggregation options | No majority vote or self-consistency. `best()` picks the highest self-reported confidence, which is uncalibrated. |
| **A4** | Critiques are not verified | `Critique.evidence` exists but the prompt never asks for it, and nothing checks that quoted text appears in the target. |
| **A5** | Weak critic roles | The answering agents also act as critics, with the same role prompt. The old code had dedicated logical, factual and completeness critics. |
| **A6** | Identity is visible | Critics see the target's agent name and stated confidence, both of which can bias them. |

## 3. No evidence that it works

| ID | Gap | Detail |
|---|---|---|
| **E1** | No evaluation harness | No benchmark, baseline or metric. |
| **E2** | No budget accounting | Providers return token usage, but `Agent` discards it. An equal-cost comparison is impossible. |
| **E3** | No trace | Prompts, raw outputs, latency and model names are not recorded, so a run cannot be inspected or replayed. |
| **E4** | Determinism is only partly supported | `seed` is forwarded, but `Agent` never sets temperature, so every call uses 0.7. The determinism test compares two identical fake responses. |

This matters because published results are unfavourable to simple debate:

- [Zhang et al. 2025](https://arxiv.org/abs/2502.08788) tested 5 debate methods on 9 benchmarks. They
  often failed to beat chain-of-thought or self-consistency, even with more compute. Mixing different
  models consistently helped.
- [Choi et al. 2025](https://arxiv.org/abs/2508.17536) found majority voting alone explains most of the
  gain credited to debate.
- [Wynn et al. 2025](https://arxiv.org/abs/2509.05396) found agents often switch from correct to
  incorrect answers after reading peers.
- [A 2026 study of 7-8B models](https://arxiv.org/abs/2605.00914) found same-model debate used 2.1-3.4x
  the tokens of self-correction for equal or lower accuracy. The README example uses a model in this
  class, with every agent on the same model.

There is positive evidence too. [Khan et al. 2024](https://arxiv.org/abs/2402.06782) found debate helps
a weaker judge who lacks the information the debaters have, and
[a 2026 paper](https://arxiv.org/abs/2601.19921) reports that diverse starting answers plus calibrated
confidence beat both plain debate and majority vote.

## 4. Engineering

| ID | Gap | Detail | Confirmed |
|---|---|---|---|
| **P1** | Sequential calls | 5 agents at 50 ms per call: 0.25 s to answer, 1.01 s for 20 critiques. Real calls take seconds. | Ran |
| **P2** | No call controls | `Agent` cannot set temperature or max tokens. Timeouts and retries are the SDK defaults and are not exposed. There is no cap on calls or tokens. | Read |
| **P3** | Unsafe index loading | `FAISSStore` loads documents with `pickle`. A crafted index file ran code when opened. | Ran |
| **P4** | Index duplication | Calling `from_directory()` repeatedly with the same `persist_directory` gave 5, 10, then 15 chunks for the same file. | Ran |
| **P5** | Prompt injection | Retrieved documents and other agents' answers are placed in the system message with no marking as untrusted. | Read |
| **P6** | Heavy install | FAISS and sentence-transformers (which pulls in PyTorch) are required even without retrieval. | Read |
| **P7** | RAG barely tested | RAG modules have 22-32% coverage. Total is 61%; Phase 0's 80% target excluded RAG. | Ran |
| **P8** | `print()` in library code | `document_loader.py` and `faiss_store.py` still print warnings, against the Phase 0 acceptance criteria. | Read |
| **P9** | Deprecated dependency | PyPDF2 is no longer maintained; its successor is `pypdf`. | Read |
| **P10** | No CI | Tests and lint run only by hand. Ruff has no project configuration, and reports 74 findings, 63 of them auto-fixable. | Ran |

## 5. Repository and release

| ID | Gap | Detail |
|---|---|---|
| **R1** | Published third-party books | The GitHub repository is public, and `main` contains textbook and paper PDFs. Merging the cleanup removes them from the current tree but **not from history**. |
| **R2** | No license file | `pyproject.toml` says MIT, but there is no `LICENSE`. Without one, others have no clear right to use the code. |
| **R3** | Package name taken | An unrelated `amar` project is on PyPI. A release needs another distribution name. |
| **R4** | Phase 0 never merged | `main` still holds the old broken code. |

## 6. What the earlier plan got right, and what should change

The [original plan](archive/2026-05-31-complete-library-design.md) correctly consolidated on one engine,
separated providers from parsing, and called for plugin strategies. Two things should change:

1. **Evaluation was Phase 4, after strategies and data generation.** It should come before strategies.
   Otherwise there is no basis for choosing which strategies to build.
2. **"Balanced general-purpose" does not distinguish the project.**
   [MALLM](https://arxiv.org/abs/2509.11656) already offers 144+ debate configurations with evaluation.
   The roadmap proposes a narrower identity.

The old duplicate code was deleted before the audit that plan required. The ideas worth recovering are
listed in the [roadmap](ROADMAP.md#ideas-to-recover-from-the-old-code).
