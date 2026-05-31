# Core Module - Simplified Agent API

The core module provides a clean, declarative API for creating and running multi-agent adversarial reasoning pipelines.

## Quick Start

```python
from src.core import Agent, infer, Argument

# Configuration
LLM_PARAMS = {
    "modelName": "Qwen/Qwen2.5-7B-Instruct",
    "url": "http://127.0.0.1:8010/v1",
    "apiKey": "EMPTY"
}

# Create agents
AGENT_1 = Agent(
    prompt="You are a conservative analyst...",
    source_files=["docs/report.pdf"],
    llm_params=LLM_PARAMS,
    memory=True
)

AGENT_2 = Agent(
    prompt="You are an optimistic strategist...",
    llm_params=LLM_PARAMS,
    memory=True
)

# Run inference
results = infer([AGENT_1, AGENT_2], "Your question here")

# Access results
for result in results:
    print(f"{result.agent}: {result.answer}")
    print(f"Confidence: {result.confidence:.1%}")
```

## Components

### Agent

The main agent class with RAG and memory support.

```python
Agent(
    prompt: str,                    # System prompt
    llm_params: dict,               # LLM configuration
    source_files: list[str] = None, # RAG source files
    memory: bool = False,            # Enable conversation memory
    shared_memory: SharedMemory = None,  # Use shared memory
    agenttype: str = "default",    # Agent type
    name: str = None,               # Agent name
)
```

**Features:**
- Automatic RAG initialization from source files
- Conversation memory (private or shared)
- Configurable agent types (default, judge, critic)
- Automatic LLM client initialization

**Example:**
```python
agent = Agent(
    prompt="You are a domain expert...",
    source_files=["docs/knowledge.pdf", "docs/notes.txt"],
    llm_params=LLM_PARAMS,
    memory=True,
    name="expert"
)

response = agent.ask("What is the best approach?")
print(response["answer"])
```

### infer()

Run multiple agents on a query.

```python
results = infer(
    agents: list[Agent],
    query: Union[str, InferenceResults, ArgumentResult],
    additional_context: str = "",
    verbose: bool = False
) -> InferenceResults
```

**Returns:** `InferenceResults` with:
- `results`: List of `InferenceResult` objects
- `query`: Original query
- `[index]` or `[agent_name]`: Access results by index or name
- `get_best_answer()`: Get highest confidence result

**Example:**
```python
results = infer([AGENT_1, AGENT_2], "Question?")

# Access by index
first_result = results[0]

# Access by name
agent1_result = results["agent_1"]

# Get best answer
best = results.get_best_answer()
```

### Argument

Structured argumentation/critique phase.

```python
argument = Argument(
    instruction: str,              # Argumentation rules
    agents: list[Agent],
    previous_results: InferenceResults,
    verbose: bool = False
)
```

**Example:**
```python
ARGUMENT_INSTRUCTION = """
Critique each answer for:
1. Logical consistency
2. Factual accuracy
3. Missing considerations
"""

argument = Argument(
    ARGUMENT_INSTRUCTION,
    AGENTS,
    level_1_results,
    verbose=True
)

# Use for judge
judge_input = argument.format_for_judge()
```

### Memory System

#### Private Memory

Each agent maintains its own conversation history:

```python
agent = Agent(
    prompt="...",
    llm_params=LLM_PARAMS,
    memory=True  # Enable private memory
)

# Agent remembers previous conversations
agent.ask("What is Python?")
agent.ask("What are its advantages?")  # Can reference previous answer
```

#### Shared Memory

Multiple agents share the same memory pool:

```python
from src.core import SharedMemory

shared = SharedMemory()

agent_1 = Agent(
    prompt="You are a researcher...",
    llm_params=LLM_PARAMS,
    shared_memory=shared
)

agent_2 = Agent(
    prompt="You are a reviewer...",
    llm_params=LLM_PARAMS,
    shared_memory=shared  # Same memory
)

# Both agents can see each other's conversations
```

## Complete Pipeline Example

```python
from src.core import Agent, infer, Argument

# 1. Configure agents
LLM_PARAMS = {...}

AGENT_1 = Agent(
    prompt="Conservative analyst...",
    llm_params=LLM_PARAMS,
    memory=True
)

AGENT_2 = Agent(
    prompt="Optimistic strategist...",
    llm_params=LLM_PARAMS,
    memory=True
)

AGENTS = [AGENT_1, AGENT_2]

# 2. Phase 1: Independent answers
query = "Should we migrate to microservices?"
level_1_results = infer(AGENTS, query)

# 3. Phase 2: Argumentation
ARGUMENT_INSTRUCTION = "Critique each other..."
argument_level = Argument(ARGUMENT_INSTRUCTION, AGENTS, level_1_results)

# 4. Phase 3: Judge
JUDGE = Agent(
    prompt="You are the final judge...",
    llm_params=LLM_PARAMS,
    agenttype='judge'
)

final_answer = infer([JUDGE], argument_level)
print(final_answer[0].answer)
```

## RAG Integration

### Automatic RAG from Files

```python
agent = Agent(
    prompt="...",
    source_files=[
        "docs/report.pdf",
        "docs/notes.txt",
        "docs/spec.md"
    ],
    llm_params=LLM_PARAMS
)

# RAG is automatically initialized
# Agent will use document context when answering
```

### Supported File Types

- **PDF**: `.pdf` (requires PyPDF2)
- **Text**: `.txt`
- **Markdown**: `.md`, `.markdown`

### RAG Configuration

```python
agent = Agent(
    prompt="...",
    source_files=["docs/"],
    llm_params=LLM_PARAMS,
    chunk_size=1000,      # Text chunk size
    chunk_overlap=200,    # Overlap between chunks
    rag_k=5              # Number of results to retrieve
)
```

## Agent Types

### Default Agent

Standard answer agent:

```python
agent = Agent(
    prompt="...",
    llm_params=LLM_PARAMS,
    agenttype="default"  # Default
)
```

### Judge Agent

Final evaluator:

```python
judge = Agent(
    prompt="You are the final judge...",
    llm_params=LLM_PARAMS,
    agenttype="judge"
)
```

### Critic Agent

For structured critique:

```python
critic = Agent(
    prompt="You are a logical critic...",
    llm_params=LLM_PARAMS,
    agenttype="critic"
)
```

## Advanced Usage

### Manual Memory Management

```python
agent = Agent(..., memory=True)

# Clear memory
agent.clear_memory()

# Check if memory enabled
if agent.has_memory:
    print("Memory is enabled")
```

### Custom RAG Store

```python
from src.RAG import FAISSStore

# Create custom store
store = FAISSStore.from_directory(
    directory_path="./docs/",
    store_id="custom",
    chunk_size=1000,
    chunk_overlap=200
)

# Use with agent
agent = Agent(
    prompt="...",
    llm_params=LLM_PARAMS,
    rag_store=store  # Pre-built store
)
```

### Accessing Results

```python
results = infer([AGENT_1, AGENT_2], "Question?")

# Iterate results
for result in results:
    print(f"{result.agent}: {result.answer}")
    print(f"Confidence: {result.confidence:.1%}")
    print(f"Reasoning: {result.reasoning}")
    print(f"Sources: {result.sources}")

# Convert to dict
data = results.to_dict()

# Format for argument phase
formatted = results.format_for_argument()
```

## Error Handling

```python
try:
    results = infer([AGENT_1, AGENT_2], query)
except Exception as e:
    print(f"Error: {e}")
    # Results may still contain partial data
```

## Best Practices

1. **Agent Naming**: Use descriptive names for easier debugging
2. **Memory Management**: Enable memory only when needed
3. **RAG Sources**: Use specific files rather than large directories
4. **Error Handling**: Wrap inference calls in try-except
5. **Verbose Mode**: Use `verbose=True` for debugging

## See Also

- Main README: `../../README.md`
- COT Module: `../cot/README.md`
- Example: `../../main.py`


