# Architecture

This describes the code as it is today. Planned changes are in [ROADMAP.md](ROADMAP.md).

## Modules

| Module | Responsibility |
|---|---|
| `amar/providers` | `LLMProvider` protocol: messages in, raw text and token usage out. `OpenAIProvider` is the only implementation. |
| `amar/io/schemas.py` | Pydantic models: `AgentAnswer`, `Critique`, and the currently unused `CritiquePacket` and `Verdict` |
| `amar/io/parsing.py` | `parse_structured()`: turns model text into a schema instance or raises `ParseError` |
| `amar/core/agent.py` | `Agent`: prompt, provider, optional memory, optional retrieval. Two operations: `answer()` and `critique()` |
| `amar/core/inference.py` | `infer()`: calls each agent in turn and collects `InferenceResults` |
| `amar/core/argument.py` | `run_argument()`: every agent critiques every other agent's successful answer |
| `amar/core/memory.py` | `Memory` (private) and `SharedMemory` (pooled, attributed by agent) |
| `amar/RAG` | Document loading, chunking, embedding and FAISS search |
| `amar/observability` | Loggers under the `amar` namespace |

`amar/core` does not import `amar/RAG`. Any object with a `search(query, k)` method that returns
results with `content` and `source` attributes works as a `rag_store`.

## One run

1. `infer(agents, query)` calls `agent.answer(query)` one agent at a time. A `ProviderError` or a
   parse failure yields an `AgentAnswer` with `failed=True`.
2. `run_argument(agents, answers)` makes up to `N * (N - 1)` sequential `critique()` calls, skipping
   self-critique and failed answers. A critique whose provider call fails is logged and dropped.
3. The caller joins answers and critiques into a string and passes it to a judge agent's `answer()`.
   This step is in the example, not the library.

Agents do not revise their answers after being critiqued.

## Prompt layout

`Agent._build_system()` puts the role prompt, memory, retrieved passages, extra context and response
format into one **system** message. `answer()` sends the query as the user message. `critique()` sends
the rules and the target's answer as the user message.

## Design rules to keep

- Providers return raw text. Only `parse_structured()` interprets it.
- Each call asks for exactly one schema.
- Each operation retrieves from documents once.
- The library logs under `amar` and never configures the root logger.
- Failures are explicit values or typed errors, never plausible-looking results.
  [Gaps C2, C4 and C7](GAP_ANALYSIS.md#1-correctness-defects) break this rule today.
