# Adversarial Multi-Agent Reasoning Library

A modular Python library for structured adversarial agentic reasoning with multiple independent agents, RAG integration, and Chain-of-Thought data generation.

## Features

- **Multiple Independent Agents**: Each agent has unique prompts, perspectives, and optional RAG sources
- **Structured Adversarial Critique**: Agents critique each other's answers across logical, factual, and completeness dimensions
- **Evaluator Synthesis**: Final judge agent synthesizes the best elements into a refined verdict
- **RAG Integration**: FAISS-based vector storage for document retrieval (PDF, TXT, MD)
- **Agent Memory**: Configurable conversation history per agent or shared memory pools
- **COT Data Generation**: Capture deliberation process for Chain-of-Thought training data

## Architecture

```
Query → Independent Agents → Argument Layer → Evaluator → Verdict
         (with RAG)          (Critiques)      (Synthesis)
```

### Key Principles

1. **Independence before interaction**: Agents generate answers in isolation
2. **Structured argumentation**: Constrained, role-based critique formats
3. **Asymmetric information flow**: Only evaluator sees all answers and critiques
4. **Knowledge grounding**: Each agent can use its own Content DB and Local RAG

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd talecom_AI

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- `openai>=1.0.0` - LLM client
- `pydantic>=2.0.0` - Data validation
- `faiss-cpu>=1.7.4` - Vector storage
- `sentence-transformers>=2.2.0` - Embeddings
- `PyPDF2>=3.0.0` - PDF processing
- `pandas>=2.0.0` - Data processing (for COT export)
- `pyarrow>=10.0.0` - Parquet support

## Quick Start

### Basic Usage

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

agents = [
    Agent(prompt="You are a conservative analyst.", provider=provider, name="cons"),
    Agent(prompt="You are an optimistic strategist.", provider=provider, name="opt"),
]

answers = infer(agents, "Should we migrate to microservices?", seed=0)
critiques = run_argument(agents, answers, seed=0)
print(answers.best().raw_answer)
```

### With RAG Sources

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.RAG.faiss_store import FAISSStore

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

# Build a RAG store from a directory of documents (PDF, TXT, MD)
store = FAISSStore.from_directory("./docs/", store_id="domain")

agent = Agent(
    prompt="You are a domain expert.",
    provider=provider,
    rag_store=store,   # pre-built vector store
    rag_k=5,           # number of chunks to retrieve
)
```

## Project Structure

```
amar/
├── main.py                    # Main pipeline example
├── requirements.txt           # Dependencies
├── README.md                  # This file
└── amar/
    ├── providers/             # LLM provider adapters (OpenAIProvider, …)
    ├── core/                  # Public agent API
    │   ├── agent.py           # Agent class
    │   ├── inference.py       # infer() → InferenceResults[AgentAnswer]
    │   ├── argument.py        # run_argument() → list[Critique]
    │   └── memory.py          # Memory / SharedMemory
    ├── io/                    # I/O helpers
    │   ├── schemas.py         # Pydantic schemas
    │   └── parsing.py         # Response parsing
    ├── observability/         # Logging, tracing
    ├── cot/                   # COT data generation
    │   ├── collector.py
    │   ├── formatter.py
    │   └── exporter.py
    ├── agents/                # Advanced agent implementations
    ├── RAG/                   # RAG components
    │   ├── document_loader.py
    │   ├── chunker.py
    │   ├── embedder.py
    │   └── faiss_store.py
    └── pipeline/              # Pipeline orchestration
```

## Examples

### Example 1: Simple Multi-Agent Deliberation

See `main.py` for a complete example with:
- 4 agents with different perspectives
- Structured argumentation phase
- Final judge synthesis

### Example 2: Chain-of-Thought Data Generation

> **Status:** The CoT/SFT data-generation modules (`cot/`, `sft_generator/`) are part
> of the legacy stack and have not yet been ported to the new provider-based API.
> They are scheduled for a later phase (see `docs/superpowers/specs/`). Use the
> three-phase `infer` / `run_argument` / judge pipeline above in the meantime.

## API Reference

### Agent

```python
Agent(
    prompt: str,                         # System prompt defining role/perspective
    provider: LLMProvider,               # e.g. OpenAIProvider(...)
    *,
    memory: bool = False,                # Enable private conversation memory
    shared_memory: SharedMemory = None,  # Use a shared memory pool instead
    rag_store=None,                      # Pre-built FAISSStore for retrieval
    rag_k: int = 5,                      # Number of RAG chunks to retrieve
    agenttype: str = "default",          # 'default', 'judge', etc.
    name: str = None,                    # Auto-generated if omitted
)
```
Two operations: `agent.answer(query, context="", *, seed=None) -> AgentAnswer` and
`agent.critique(target, rules, *, topic="", seed=None) -> Critique`.

### infer()

```python
from amar.core.inference import infer

results: InferenceResults = infer(
    agents: list[Agent],
    query: str,
    seed: int = 0,
) -> InferenceResults
# Each element is an AgentAnswer(agent_id, raw_answer, confidence,
#   reasoning, sources, failed)
```

### run_argument()

```python
from amar.core.argument import run_argument

critiques: list[Critique] = run_argument(
    agents: list[Agent],
    prior: InferenceResults,
    rules: str = DEFAULT_RULES,
    *,
    topic: str = "",
    seed: int = 0,
)
# Each Critique has: critic_agent_id, target_agent_id, issue_type,
#   description, severity, suggested_fix, evidence
```

## Supported File Formats

### RAG Sources
- **PDF**: `.pdf` files (requires PyPDF2)
- **Text**: `.txt` files
- **Markdown**: `.md`, `.markdown` files

### COT Export Formats
- **JSONL**: One JSON object per line (ideal for fine-tuning)
- **JSON**: Structured JSON files (human-readable)
- **Parquet**: Columnar format (efficient for large datasets)

## Configuration

### LLM Setup

The library works with any OpenAI-compatible API. For local models:

```bash
# Using vLLM
python -m vllm.entrypoints.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --port 8010
```

Then configure:
```python
from amar.providers import OpenAIProvider

provider = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)
```

## Advanced Usage

### Custom Agent Types

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

# Judge agent
judge = Agent(
    prompt="You are the final judge...",
    provider=provider,
    agenttype='judge',
    name="judge",
)
```

### RAG Configuration

```python
from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.RAG import FAISSStore, DocumentLoader, TextChunker

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

# Custom RAG setup
loader = DocumentLoader()
documents = loader.load_directory("./docs/")

chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
chunks = []
for doc in documents:
    chunks.extend(chunker.chunk_text(doc.content, source=doc.source))

store = FAISSStore(store_id="custom")
store.add_chunks(chunks)

# Use with agent
agent = Agent(
    prompt="...",
    provider=provider,
    rag_store=store,  # Use pre-built store
)
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Add your license here]

## Citation

If you use this library in your research, please cite:

```bibtex
@software{adversarial_agents,
  title = {Adversarial Multi-Agent Reasoning Library},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/talecom_AI}
}
```

## Acknowledgments

- Inspired by debate-style alignment and reviewer-author workflows
- Built on OpenAI-compatible APIs and FAISS vector storage


