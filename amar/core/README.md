# Core Module

The `core` package is the public API for creating agents and running multi-agent adversarial reasoning pipelines.

## Quick Start

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

provider = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

agents = [
    Agent(prompt="You are a conservative analyst.", provider=provider, name="cons"),
    Agent(prompt="You are an optimistic strategist.", provider=provider, name="opt"),
]

# Phase 1: Independent answers
answers = infer(agents, "Should we migrate to microservices?", seed=0)

# Phase 2: Structured critique
critiques = run_argument(agents, answers, seed=0)

# Best answer by confidence
print(answers.best().raw_answer)
```

## Components

### Agent

Creates an agent with a fixed system prompt and an LLM provider.

```python
from amar.core.agent import Agent

Agent(
    prompt: str,                         # System prompt defining role/perspective
    provider,                            # e.g. OpenAIProvider(...)
    *,
    memory: bool = False,                # Enable private conversation memory
    shared_memory: SharedMemory = None,  # Use a shared memory pool instead
    rag_store=None,                      # Pre-built FAISSStore for retrieval
    rag_k: int = 5,                      # Number of RAG chunks to retrieve
    agenttype: str = "default",          # 'default', 'judge', etc.
    name: str = None,                    # Auto-generated if omitted
)
```

**Operations:**

```python
# Get a structured answer
result: AgentAnswer = agent.answer(query, context="", *, seed=None)

# Critique another agent's answer
critique: Critique = agent.critique(target, rules, *, topic="", seed=None)
```

**`AgentAnswer` fields:**

| Field | Type | Description |
|---|---|---|
| `agent_id` | `str` | ID of the responding agent |
| `raw_answer` | `str` | The agent's answer text |
| `confidence` | `float` | Self-reported confidence (0–1) |
| `reasoning` | `str` | Chain-of-thought explanation |
| `sources` | `list[str]` | RAG source references (empty if no RAG) |
| `assumptions` | `list[str]` | Stated assumptions |
| `failed` | `bool` | `True` if the call failed or parsing errored |

**Example:**

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

agent = Agent(prompt="You are a domain expert.", provider=provider, name="expert")

result = agent.answer("What is the best approach for distributed caching?")
print(result.raw_answer)
print(f"Confidence: {result.confidence:.0%}")
```

---

### infer()

Runs all agents on the same query, one after another, and returns a unified result set.

```python
from amar.core.inference import infer

results: InferenceResults = infer(
    agents: list[Agent],
    query: str,
    context: str = "",
    *,
    seed: int = None,
)
```

**`InferenceResults`** is iterable and indexable:

```python
# Iterate
for answer in results:
    print(f"{answer.agent_id}: {answer.raw_answer}")

# Index by position
first = results[0]

# Index by agent id
cons_answer = results["cons"]

# Highest-confidence non-failed answer
best = results.best()
```

**Example:**

```python
answers = infer(agents, "Should we adopt GraphQL?", seed=0)
print(answers.best().raw_answer)
```

---

### run_argument()

Each agent critiques every other agent's non-failed answer, returning a flat list of `Critique` objects.

```python
from amar.core.argument import run_argument

critiques: list[Critique] = run_argument(
    agents: list[Agent],
    prior: InferenceResults,
    rules: str = DEFAULT_RULES,
    *,
    topic: str = "",
    seed: int = None,
)
```

**`Critique` fields:**

| Field | Type | Description |
|---|---|---|
| `critic_agent_id` | `str` | Agent that produced the critique |
| `target_agent_id` | `str` | Agent whose answer was critiqued |
| `issue_type` | `IssueType` | One of `logical`, `factual`, `completeness` |
| `description` | `str` | Detailed description of the issue |
| `severity` | `str` | `low`, `medium`, `high`, or `critical` |
| `suggested_fix` | `str` | Suggested improvement |
| `evidence` | `str` | Evidence supporting the critique |

**Example:**

```python
critiques = run_argument(agents, answers, seed=0)
for c in critiques:
    print(f"{c.critic_agent_id} → {c.target_agent_id}: [{c.issue_type}] {c.description}")
```

---

## Memory

### Private Memory

Each agent maintains its own conversation history when `memory=True`:

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent

provider = OpenAIProvider(model="...", base_url="...", api_key="...")

agent = Agent(
    prompt="You are a research assistant.",
    provider=provider,
    memory=True,
    name="researcher",
)

agent.answer("What is Python?")
agent.answer("What are its main strengths?")  # history injected into context
```

### Shared Memory

Multiple agents share the same memory pool via `SharedMemory`:

```python
from amar.core.memory import SharedMemory
from amar.core.agent import Agent

shared = SharedMemory()

agent_a = Agent(prompt="You are a researcher.", provider=provider,
                shared_memory=shared, name="researcher")
agent_b = Agent(prompt="You are a reviewer.", provider=provider,
                shared_memory=shared, name="reviewer")

# Both agents read and write to the same history
agent_a.answer("Describe the key findings.")
agent_b.answer("Challenge those findings.")  # sees agent_a's prior exchange
```

---

## Complete Pipeline Example

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

provider = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

agents = [
    Agent(prompt="You are a conservative analyst.", provider=provider, name="cons"),
    Agent(prompt="You are an optimistic strategist.", provider=provider, name="opt"),
    Agent(prompt="You are a risk-aware engineer.", provider=provider, name="eng"),
]

query = "Should we rewrite the backend in Rust?"

# Phase 1: independent answers
answers = infer(agents, query, seed=0)

# Phase 2: adversarial critique
critiques = run_argument(agents, answers, seed=0)

# Phase 3: judge synthesis (optional)
judge = Agent(
    prompt="You are the final evaluator. Synthesise all answers and critiques.",
    provider=provider,
    agenttype="judge",
    name="judge",
)

context = "\n".join(
    f"[{a.agent_id}] {a.raw_answer}" for a in answers
)
context += "\n" + "\n".join(
    f"[critique] {c.critic_agent_id}→{c.target_agent_id}: {c.description}"
    for c in critiques
)
verdict = judge.answer(query, context=context, seed=0)
print(verdict.raw_answer)
```

---

## RAG Integration

Attach a pre-built `FAISSStore` to provide document context at query time:

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.RAG.faiss_store import FAISSStore

provider = OpenAIProvider(model="...", base_url="...", api_key="...")

store = FAISSStore.from_directory("./docs/", store_id="domain")

agent = Agent(
    prompt="You are a domain expert.",
    provider=provider,
    rag_store=store,
    rag_k=5,
    name="rag_expert",
)

result = agent.answer("What does the specification say about rate limits?")
print(result.sources)   # list of source references from retrieved chunks
```

**Supported file types:** `.pdf` (requires PyPDF2), `.txt`, `.md` / `.markdown`.

---

## See Also

- Root README: `../../README.md`
- Architecture: `../../docs/ARCHITECTURE.md`
- Known gaps: `../../docs/GAP_ANALYSIS.md`
