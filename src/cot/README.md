# COT (Chain-of-Thought) Data Generation Module

This module captures the multi-agent deliberation process to generate rich Chain-of-Thought training data for LLM fine-tuning.

## Overview

The COT module provides tools to:
1. **Collect** deliberation data from the adversarial pipeline
2. **Format** data into different structures (full trace, reasoning chain, training examples)
3. **Export** to multiple formats (JSONL, JSON, Parquet)

## Quick Start

```python
from src.cot import COTCollector, COTExporter

# Initialize collector
collector = COTCollector(model_name="Qwen/Qwen2.5-7B-Instruct")

# Run pipeline (automatically captures data)
result = collector.run(
    agents=AGENTS,
    query="Your question here",
    argument_instruction=ARGUMENT_INSTRUCTION,
    judge=JUDGE,
    verbose=True
)

# Export in all formats
COTExporter.export_all(
    records=collector.get_records(),
    output_dir="./cot_data/",
    formats=["jsonl", "json", "parquet"]
)
```

## Components

### COTCollector

Captures pipeline execution data:

```python
collector = COTCollector(model_name="model-name")

# Automatic collection via run()
result = collector.run(agents, query, instruction, judge)

# Or manual collection
collector.start_collection(query)
collector.add_agent_results(results)
collector.add_critiques(argument_result)
collector.add_judge_verdict(judge_results)
record = collector.finish_collection()
```

**Captured Data:**
- Agent answers with confidence and reasoning
- Critiques between agents
- Judge verdict
- Metadata (timestamps, duration, model info)

### COTFormatter

Formats records into different structures:

#### 1. Full Trace

Complete deliberation record:

```python
from src.cot import COTFormatter

full_trace = COTFormatter.to_full_trace(record)
# Returns: FullTraceRecord with all agents, critiques, verdict
```

Structure:
```json
{
  "id": "uuid",
  "query": "original question",
  "agents": [
    {"name": "agent_1", "answer": "...", "confidence": 0.8, "reasoning": "..."}
  ],
  "critiques": [
    {"critic": "agent_1", "target": "agent_2", "critique": "...", "severity": "high"}
  ],
  "judge_verdict": {"answer": "...", "confidence": 0.9, "reasoning": "..."},
  "metadata": {"timestamp": "...", "model": "...", "duration_ms": 1234}
}
```

#### 2. Reasoning Chain

Collapsed COT narrative for fine-tuning:

```python
reasoning_chain = COTFormatter.to_reasoning_chain(record)
# Returns: ReasoningChainRecord with synthesized COT
```

Structure:
```json
{
  "id": "uuid",
  "query": "original question",
  "chain_of_thought": "Agent 1 said... Agent 2 argued... Critiques raised... Final synthesis...",
  "answer": "final answer",
  "confidence": 0.9
}
```

#### 3. Training Example

Ready for fine-tuning:

```python
training_example = COTFormatter.to_training_example(record)
# Returns: TrainingExample with instruction, input, output
```

Structure:
```json
{
  "id": "uuid",
  "instruction": "Answer with detailed reasoning...",
  "input": "original question",
  "output": "reasoning process + final answer",
  "metadata": {...}
}
```

### COTExporter

Exports data to multiple formats:

#### JSONL Export

```python
COTExporter.export_jsonl(
    records=records,
    path="./cot_data/full_trace.jsonl",
    format_type="full_trace"
)
```

One JSON object per line - ideal for streaming and fine-tuning.

#### JSON Export

```python
COTExporter.export_json(
    records=records,
    path="./cot_data/reasoning_chain.json",
    format_type="reasoning_chain",
    indent=2
)
```

Human-readable structured format.

#### Parquet Export

```python
COTExporter.export_parquet(
    records=records,
    path="./cot_data/training_example.parquet",
    format_type="training_example"
)
```

Columnar format - efficient for large datasets.

#### Export All

```python
# Export all structures in all formats
COTExporter.export_all(
    records=records,
    output_dir="./cot_data/",
    formats=["jsonl", "json", "parquet"],
    include_all_structures=True
)
```

Creates:
- `full_trace.jsonl`, `full_trace.json`, `full_trace.parquet`
- `reasoning_chain.jsonl`, `reasoning_chain.json`, `reasoning_chain.parquet`
- `training_example.jsonl`, `training_example.json`, `training_example.parquet`

#### Combined Export

```python
# Export all structures combined in each format
COTExporter.export_combined(
    records=records,
    output_dir="./cot_data/",
    formats=["jsonl", "json", "parquet"]
)
```

Creates:
- `all_structures.jsonl` - Contains full_trace, reasoning_chain, and training_example for each record
- `all_structures.json`
- `all_structures.parquet`

## Usage Examples

### Batch Processing

```python
queries = [
    "Question 1?",
    "Question 2?",
    "Question 3?",
]

collector = COTCollector(model_name="model-name")

for query in queries:
    collector.run(AGENTS, query, ARGUMENT_INSTRUCTION, JUDGE)

# Export all at once
COTExporter.export_all(
    collector.get_records(),
    output_dir="./cot_data/batch/",
    formats=["jsonl", "json", "parquet"]
)
```

### Single Record Export

```python
collector = COTCollector()
result = collector.run(AGENTS, query, ARGUMENT_INSTRUCTION, JUDGE)

record = collector.get_last_record()

# Export single record
COTExporter.export_jsonl(
    records=[record],
    path="./cot_data/single.jsonl",
    format_type="reasoning_chain"
)
```

### Custom Formatting

```python
from src.cot import COTFormatter

record = collector.get_last_record()

# Get all format variants
all_formats = COTFormatter.format_all(record)

print(all_formats["full_trace"])
print(all_formats["reasoning_chain"])
print(all_formats["training_example"])
```

## Data Structures

### COTRecord

Raw collected record:

```python
@dataclass
class COTRecord:
    id: str
    query: str
    timestamp: str
    agents: List[Dict[str, Any]]
    critiques: List[Dict[str, Any]]
    judge_verdict: Optional[Dict[str, Any]]
    metadata: Dict[str, Any]
```

### FullTraceRecord

Complete deliberation:

```python
@dataclass
class FullTraceRecord:
    id: str
    query: str
    agents: List[Dict[str, Any]]
    critiques: List[Dict[str, Any]]
    judge_verdict: Dict[str, Any]
    metadata: Dict[str, Any]
```

### ReasoningChainRecord

Collapsed COT:

```python
@dataclass
class ReasoningChainRecord:
    id: str
    query: str
    chain_of_thought: str
    answer: str
    confidence: float
    metadata: Dict[str, Any]
```

### TrainingExample

Fine-tuning format:

```python
@dataclass
class TrainingExample:
    id: str
    instruction: str
    input: str
    output: str
    metadata: Dict[str, Any]
```

## Utilities

### Helper Functions

```python
from src.cot import generate_id, get_timestamp, format_confidence

# Generate unique ID
record_id = generate_id()

# Get timestamp
timestamp = get_timestamp()

# Format confidence
conf = format_confidence(0.854321)  # Returns 0.85
```

## Best Practices

1. **Batch Processing**: Collect multiple queries before exporting for efficiency
2. **Format Selection**: Use JSONL for fine-tuning, JSON for inspection, Parquet for analysis
3. **Memory Management**: Clear collector after large batches: `collector.clear()`
4. **Error Handling**: Wrap collector.run() in try-except to capture errors in metadata

## Integration with Fine-Tuning

### For OpenAI Fine-Tuning

```python
# Export training examples
COTExporter.export_jsonl(
    records=records,
    path="training_data.jsonl",
    format_type="training_example"
)

# Format: {"instruction": "...", "input": "...", "output": "..."}
```

### For Custom Fine-Tuning

```python
# Export reasoning chains
COTExporter.export_jsonl(
    records=records,
    path="cot_data.jsonl",
    format_type="reasoning_chain"
)

# Format: {"query": "...", "chain_of_thought": "...", "answer": "..."}
```

## Troubleshooting

### Parquet Export Fails

Ensure pandas and pyarrow are installed:
```bash
pip install pandas pyarrow
```

### Memory Issues

For large datasets:
- Export in batches
- Use Parquet format (more efficient)
- Clear collector periodically: `collector.clear()`

### Missing Data

Check that:
- Agents returned valid responses
- Argument phase completed successfully
- Judge verdict was generated

## See Also

- Main project README: `../../README.md`
- Example script: `../../generate_cot_data.py`


