# AMAR: Adversarial Multi-Agent Reasoning Library

AMAR is a small Python library in which several LLM agents answer a question independently,
critique each other's answers in a structured format, and hand the result to a judge.

> **Status: alpha.** The single-round pipeline runs, but it has known correctness defects,
> and nothing here has yet been shown to beat a single model given the same token budget.
> See [the gap analysis](docs/GAP_ANALYSIS.md) and [the roadmap](docs/ROADMAP.md).

```
query -> infer()              each agent answers alone        -> InferenceResults
      -> run_argument()       each agent critiques the others -> list[Critique]
      -> judge.answer(...)    a judge agent synthesises       -> AgentAnswer
```

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/saumilyagupta/Adversarial-Multi-Agent-Reasoning-Library.git
cd Adversarial-Multi-Agent-Reasoning-Library
pip install -e ".[dev]"
```

Install from this repository only. The `amar` package on PyPI is an unrelated project.

## Quick start

AMAR talks to any OpenAI-compatible endpoint, such as OpenAI, vLLM or Gemini's compatibility API.

```python
from amar.core import Agent, infer, run_argument
from amar.providers import OpenAIProvider

provider = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

agents = [
    Agent(prompt="You are a conservative analyst.", provider=provider, name="conservative"),
    Agent(prompt="You are an optimistic strategist.", provider=provider, name="optimistic"),
]

answers = infer(agents, "Should we migrate to microservices?")
critiques = run_argument(agents, answers)

for c in critiques:
    print(f"{c.critic_agent_id} -> {c.target_agent_id} [{c.severity.value}] {c.description}")
```

[examples/basic_debate.py](examples/basic_debate.py) adds the judge step. Each agent takes its own
`provider`, so you can mix models in one run.

To ground an agent in documents (`.pdf`, `.txt`, `.md`), build a store and pass it in:

```python
from amar.RAG import FAISSStore

store = FAISSStore.from_directory("./my_docs", store_id="domain")
agent = Agent(prompt="You are a domain expert.", provider=provider, rag_store=store)
```

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the code works today, module by module |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | What is broken or missing, and how each gap was confirmed |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Proposed improvements, order, and exit criteria |
| [amar/core/README.md](amar/core/README.md) | API reference for the core module |
| [docs/archive/](docs/archive/) | Earlier design documents, kept for history |

## Development

```bash
pytest --cov=amar
ruff check .
```

Tests use a fake provider, so they need no network access or API key.
