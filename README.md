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

provider = OpenAIProvider(model="Qwen/Qwen2.5-7B-Instruct",
                          base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")

# Agent with document sources
agent = Agent(
    prompt="You are a domain expert...",
    source_files=[
        "docs/technical_spec.pdf",
        "docs/case_studies.txt",
        "docs/notes.md"
    ],
    provider=provider,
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

### Example 2: COT Data Generation

See `generate_cot_data.py` for generating Chain-of-Thought training data:

```python
from src.cot import COTCollector, COTExporter

collector = COTCollector(model_name="Qwen/Qwen2.5-7B-Instruct")

# Run pipeline and collect data
result = collector.run(AGENTS, query, ARGUMENT_INSTRUCTION, JUDGE)

# Export in all formats
COTExporter.export_all(
    records=collector.get_records(),
    output_dir="./cot_data/",
    formats=["jsonl", "json", "parquet"]
)
```

## API Reference

### Agent

```python
from amar.core.agent import Agent

Agent(
    prompt: str,                    # System prompt
    provider: OpenAIProvider,       # LLM provider instance
    source_files: list[str] = None, # RAG source files
    agenttype: str = "default",     # Agent type ("default" or "judge")
    name: str = None,               # Agent name
)
```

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


