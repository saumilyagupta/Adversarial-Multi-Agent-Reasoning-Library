# Core API

`Debate` runs the whole loop. Use the parts below it to build a different one.

## Debate

```python
Debate(
    agents,                 # list[Agent]
    judge,                  # Judge
    critics=None,           # list[Agent]; default: the agents review each other
    rounds=1,               # critique and revision rounds; 0 goes straight to the judge
    rules=DEFAULT_RULES,    # instructions for critics
    budget=None,            # Budget(max_tokens=..., max_calls=...)
    max_workers=4,          # concurrent model calls
).run(query, seed=None)     # -> DebateRun
```

A debate ends early if a round changes no answer. All participant names must be unique.

| `DebateRun` field | Contents |
|---|---|
| `verdict` | `final_answer`, `reasoning`, `confidence`, `rulings`, `contributing_agents`, `sources`, `failed`, `error` |
| `initial_answers`, `final_answers` | `AgentAnswer` lists from before and after the rounds |
| `rounds` | For each round, the critics' `reports` and the authors' `revisions` |
| `critiques` | All critiques from all rounds |
| `calls`, `usage` | One record per model call, and total tokens |
| `budget_exhausted` | True if the budget prevented a call |

`run.save(path)` and `DebateRun.load(path)` write and read JSON.

**Failures do not raise.** Check `failed` on verdicts, answers, reports and revisions.
Configuration mistakes raise `ValueError`.

**Budget.** `max_calls` is exact, with one call held back for the judge. For `max_tokens`, the debate
stops at 80% to leave room for the judge. Tokens are only known after a call, so calls in progress can
exceed the limit. If they use all of it, the judge does not run. Backends that report no usage get an
estimate, marked `tokens_estimated`.

## Agent

```python
Agent(prompt, provider, name=None, temperature=None, max_tokens=None,
      memory=False, shared_memory=None, rag_store=None, rag_k=5)
```

| Method | Returns |
|---|---|
| `answer(query, context="")` | `AgentAnswer` |
| `critique(question, target, rules=...)` | `CritiqueReport`; no critiques and `failed=False` means no issues found |
| `revise(question, own_answer, critiques)` | `Revision`; the answer changes only if a critique is accepted |

These three raise `ProviderError` if the model call fails. Unparseable output is retried once and then
returned with `failed=True`.

`rag_store` can be any object with `search(query, k)` returning items that have `content` and `source`.

## Judge

`Judge(provider, prompt=..., name="judge").decide(query, answers, critiques, responses)` returns a
`Verdict` with exactly one ruling per critique. It never raises for a failed call.

## Building blocks

- `infer(agents, query)` returns `InferenceResults`: independent answers in agent order.
- `run_argument(critics, results)` returns `ArgumentResults`: iterates over critiques, with `.reports`,
  `.failures` and `.for_target(name)`.
- `critic_panel(provider)` returns logic, fact and completeness critics.
- `Memory` and `SharedMemory` hold earlier exchanges. `Debate` stores each agent's final answer.

## Writing a provider

Implement `complete(messages, *, temperature, seed, response_format, max_tokens) -> Completion`. It must
be safe to call from several threads and raise `ProviderError` on failure. `None` means the backend's
default. An optional `model` attribute is recorded in the trace.
