# AMAR: Adversarial Multi-Agent Reasoning Library

AMAR runs a debate between LLM agents and keeps a full account of it. Agents answer
independently, critique each other, and accept or rebut each critique. A judge then rules on every
critique and gives a final answer.

- **Accountable critiques.** Each critique quotes what it attacks, the quote is checked against the
  answer, and it ends with a ruling: accepted, rejected or unresolved.
- **Full trace.** Every prompt, reply, token count and error is recorded and can be saved.
- **Bounded cost.** Set a limit on calls or tokens for a run.

> **Status: alpha.** The loop is covered by tests that use fake models. Whether it beats a single
> model given the same token budget **has not been measured yet**, and published results for simple
> debate are mixed. Measuring that is the next step in [the roadmap](docs/ROADMAP.md).

## Install

Requires Python 3.10+. Install from this repository; the `amar` package on PyPI is unrelated.

```bash
git clone https://github.com/saumilyagupta/Adversarial-Multi-Agent-Reasoning-Library.git
cd Adversarial-Multi-Agent-Reasoning-Library
pip install -e .            # add [rag] for document retrieval, [dev] for tests
```

## Quick start

AMAR talks to any OpenAI-compatible endpoint, such as OpenAI, vLLM or Gemini's compatibility API.

```python
from amar import Agent, Budget, Debate, Judge, OpenAIProvider

provider = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

debate = Debate(
    agents=[
        Agent("You are a risk-averse analyst.", provider, name="conservative"),
        Agent("You are a growth-oriented strategist.", provider, name="optimistic"),
    ],
    judge=Judge(provider),
    budget=Budget(max_calls=20),
)
run = debate.run("Should we migrate to microservices?")

print(run.verdict.final_answer)
for ruling in run.verdict.rulings:
    print(ruling.critique_id, ruling.decision.value, ruling.reason)
print(run.usage.total_tokens)
run.save("run.json")
```

Give agents different providers where you can. Research so far suggests that mixing models helps more
than adding copies of one model.

**Separate critics.** `Debate(..., critics=critic_panel(provider))` uses three specialists (logic,
facts, completeness) instead of having the agents review each other.

**Documents.** With the `[rag]` extra, an agent can answer from `.pdf`, `.txt` and `.md` files:

```python
from amar.RAG import FAISSStore

store = FAISSStore.from_directory("./my_docs", store_id="domain")
agent = Agent("You are a domain expert.", provider, name="expert", rag_store=store)
```

A saved run contains full prompts and replies, including any private text in them.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How it works and why it is built this way |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Direction, order of work and exit criteria |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | Known gaps, open and closed |
| [amar/core/README.md](amar/core/README.md) | API reference |
| [docs/archive/](docs/archive/) | Earlier design documents, kept for history |

## Development

```bash
pip install -e ".[dev]"
pytest --cov=amar
ruff check .
```

Tests use fake providers, so they need no network access or API key.

## License

No license has been chosen, so default copyright applies and all rights are reserved.
