---
name: TeleLogs COT Dataset
overview: Create an enriched COT dataset using the TeleLogs benchmark, aligning agent definitions with the 8 official root causes, loading ground truth labels, and generating structured verdicts with detailed reasoning chains.
todos:
  - id: align-agents
    content: Re-align all 4 agent prompts with TeleLogs C1-C8 numbering and add COT output format
    status: completed
  - id: add-dataset-loader
    content: Add TeleLogs dataset loading from Hugging Face with ground truth extraction
    status: completed
  - id: update-collector
    content: Update COTCollector to track ground truth and correctness validation
    status: completed
  - id: update-cot-record
    content: Enhance COTRecord dataclass with ground_truth and is_correct fields
    status: completed
  - id: update-main-loop
    content: Update main generation loop to process TeleLogs data and validate against ground truth
    status: completed
---

# TeleLogs COT Dataset Generation

## Overview

Align the multi-agent system with TeleLogs' 8 root causes, load the dataset with ground truth answers, and generate enriched COT training data with structured verdicts + detailed reasoning.

## TeleLogs Root Causes (Official Numbering)

| ID | Root Cause | Agent ||----|------------|-------|| C1 | Vehicle speed > 40 km/h | Mobility Expert || C2 | Downtilt too large (weak far-end) | Coverage Expert || C3 | Coverage distance > 1km (poor RSRP) | Coverage Expert || C4 | Non-colocated co-frequency interference | Interference Expert || C5 | PCI mod 30 collision | Interference Expert || C6 | Frequent handovers | Mobility Expert || C7 | Misconfigured HO thresholds | Mobility Expert || C8 | Scheduled RBs < 160 | Scheduling Expert |

## Key Files to Modify

1. **[generate_cot_data.py](generate_cot_data.py)** - Re-align agents, add dataset loading, update main loop
2. **[src/cot/collector.py](src/cot/collector.py)** - Add ground truth tracking and correctness validation

## Implementation Details

### 1. Agent Prompt Restructuring

Update each agent's prompt to:

- Use correct TeleLogs C1-C8 numbering
- Provide **structured verdict** (YES/NO for each assigned cause)
- Include **detailed COT reasoning** with step-by-step evidence analysis
```javascript
## Output Format:
{
  "verdicts": {"C2": "YES/NO", "C3": "YES/NO"},
  "reasoning_chain": [
    "Step 1: Observed RSRP = -105 dBm at 1.2km distance...",
    "Step 2: This indicates coverage degradation because...",
    "Step 3: Checking downtilt configuration..."
  ],
  "final_assessment": "C3 is the dominant cause because..."
}
```




### 2. TeleLogs Dataset Loader

Add function to load dataset from Hugging Face:

```python
from datasets import load_dataset

def load_telelogs_dataset(split="test"):
    dataset = load_dataset("netop/TeleLogs", split=split)
    return dataset
```



### 3. COT Record Enhancement

Update `COTRecord` to include:

- `ground_truth`: The correct root cause(s) from TeleLogs
- `is_correct`: Whether the judge's verdict matches ground truth
- `agent_correctness`: Per-agent accuracy tracking

### 4. Agent Assignment

| Agent | Causes | Focus ||-------|--------|-------|| Coverage Expert | C2, C3 | Antenna downtilt, coverage distance || Interference Expert | C4, C5 | Co-freq overlap, PCI mod 30 || Mobility Expert | C1, C6, C7 | Speed, handovers, HO thresholds || Scheduling Expert | C8 | RB allocation |

## Data Flow

```mermaid
flowchart TD
    A[Load TeleLogs Dataset] --> B[Extract Query + Ground Truth]
    B --> C[Run Multi-Agent Pipeline]
    C --> D[Agent 1: Coverage Analysis]
    C --> E[Agent 2: Interference Analysis]
    C --> F[Agent 3: Mobility Analysis]
    C --> G[Agent 4: Scheduling Analysis]
    D --> H[Cross-Domain Critique]
    E --> H
    F --> H
    G --> H
    H --> I[Judge Final Verdict]
    I --> J[Compare with Ground Truth]
    J --> K[Generate COT Record]
    K --> L{Correct?}
    L -->|Yes| M[Mark as Validated]
    L -->|No| N[Flag for Analysis]
    M --> O[Export Enriched COT]
    N --> O
```



## COT Output Structure

Each record will contain:

```json
{
  "id": "...",
  "query": "Network telemetry data...",
  "ground_truth": ["C3"],
  "agents": [
    {
      "name": "coverage_expert",
      "verdicts": {"C2": "NO", "C3": "YES"},
      "reasoning_chain": ["Step 1...", "Step 2..."],
      "confidence": 0.85
    }
  ],
  "critiques": [...],
  "judge_verdict": {
    "answer": "C3",
    "reasoning": "..."
  },
  "is_correct": true,
  "metadata": {...}
}







```