# Architecture

## The loop

```
query
  -> infer          every agent answers alone                  AgentAnswer
  -> run_argument   critics review answers they did not write  CritiqueReport -> Critique
  -> revise         authors accept or rebut each critique      Revision
     (repeat for `rounds`, stop early if nothing changed)
  -> Judge.decide   rules on every critique, final answer      Verdict -> Ruling
  = DebateRun       all of the above, plus every model call
```

## Modules

| Module | Responsibility |
|---|---|
| `amar/core/debate.py` | `Debate` and `DebateRun`: the loop and its result |
| `amar/core/agent.py` | `Agent`: answer, critique, revise. Also checks quotes. |
| `amar/core/judge.py` | `Judge` |
| `amar/core/inference.py`, `argument.py` | The answer and critique phases |
| `amar/core/calls.py` | `CallLog`: records every model call, enforces the budget, retries invalid replies |
| `amar/core/prompts.py` | All prompt text |
| `amar/core/memory.py` | Private and shared conversation memory |
| `amar/io` | Schemas and the parser |
| `amar/providers` | `LLMProvider` protocol and `OpenAIProvider` |
| `amar/RAG` | Optional retrieval. `amar/core` never imports it. |

## Design decisions

**Drafts are separate from results.** A model fills in a small draft (`AnswerDraft`, `CritiqueDraft`).
The library copies it into a result and adds identity, sources and status itself. Model output therefore
cannot mark itself as failed, claim a source or impersonate another agent.

**A failure never looks like a result.** Each result type has a `failed` flag. Critics must return an
explicit empty list to say "no issues", so an unreadable reply cannot be mistaken for approval or for a
criticism.

**An answer changes only when a critique is accepted.** Studies find that agents in debates often abandon
correct answers to agree with peers. Here an agent must name the critique that persuaded it, and the
library discards a rewrite that comes with no acceptance. This makes drift visible. It does not prove
that the accepted critique was right.

**Quotes are checked, not trusted.** The library compares each quote with the answer, ignoring case,
spacing and quotation-mark style. A quote that is not found is flagged to the author and the judge. The
critique is kept, because the point may stand even when the quote is inexact.

**Reviewers do not see names or confidence.** Critics, authors and the judge see content only. The judge
sees numbered answers. This follows evidence that models defer to identity; the effect in AMAR has not
been measured. A role can still show through an answer's own wording.

**Independence is enforced.** `infer()` reads all memory before the first call and writes after the last.
Critics do not use memory, since a shared pool could contain other agents' answers.

**Instructions and data are separate.** The system message holds only the role, task and format.
Questions, documents, answers and critiques go in the user message inside marked blocks. The end marker
contains a hash of the content, so text cannot close its own block. This lowers the risk of prompt
injection but does not remove it.

**Every call goes through `CallLog`.** That makes the trace complete and gives the budget one place to
act. One call and 20% of tokens are held back so that a debate cut short can still reach a verdict.

**Threads, not async.** The work is waiting on the network, threads keep the API synchronous, and
providers only need to be thread-safe. Results keep their input order. Order in the trace can vary between
runs.

**Saved indexes use JSON, not pickle.** Opening a pickle file can run code. Old pickle indexes are refused
with an instruction to rebuild. FAISS still parses its own binary file, so open indexes only from sources
you trust.

## Known limits

- The same seed does not guarantee the same output; that depends on the backend.
- Quote checking confirms that text appears in the answer. It says nothing about whether the criticism is
  correct.
- In later rounds, critics see revised answers but not earlier rebuttals, so they can repeat a point.
