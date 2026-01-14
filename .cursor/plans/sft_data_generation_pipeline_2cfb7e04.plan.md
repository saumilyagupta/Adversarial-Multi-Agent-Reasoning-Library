---
name: SFT Data Generation Pipeline
overview: Implement the SFT data generation pipeline from the TeleLogs paper (Fig. 3) to generate supervised fine-tuning data from the telelogs_data using multi-agent reasoning with two prompting strategies (contradiction/elimination), majority voting, and a 3-task format aggregator.
todos:
  - id: create-folder
    content: Create sft_generator/ folder structure with __init__.py and config.py
    status: completed
  - id: implement-strategies
    content: Implement contradiction and elimination prompting strategies in strategies.py
    status: completed
    dependencies:
      - create-folder
  - id: implement-multiagent
    content: Implement multi-agent trajectory generation in multi_agent.py
    status: completed
    dependencies:
      - implement-strategies
  - id: implement-voting
    content: Implement majority voting and filtering in majority_voting.py
    status: completed
    dependencies:
      - implement-multiagent
  - id: implement-aggregator
    content: Implement 3-task format aggregator in aggregator.py
    status: completed
    dependencies:
      - implement-voting
  - id: implement-exporter
    content: Implement HuggingFace + JSONL exporter in exporter.py
    status: completed
    dependencies:
      - implement-aggregator
  - id: implement-main
    content: Create main entry point generate_sft.py with CLI
    status: completed
    dependencies:
      - implement-exporter
---

# SFT Data Generation Pipeline

Implementation of the multi-agent SFT data generation pipeline from Figure 3 of the TeleLogs paper, creating high-quality supervised fine-tuning data for 5G RCA.

## Architecture Overview

```mermaid
flowchart TB
    subgraph Input [Input Data]
        Data[(telelogs_data)]
        Books[(Telelog PDFs)]
    end
    
    subgraph Sampling [Data Sampling]
        Sample["(q_i, c_i) ~ p_D"]
    end
    
    subgraph Agents [Multi-Agent Generation]
        Strategy1[Contradiction Strategy]
        Strategy2[Elimination Strategy]
        Agent1[Agent 1]
        Agent2[Agent 2]
        Agent3[Agent 3]
        Agent4[Agent 4]
    end
    
    subgraph Filtering [Majority Voting]
        Vote["σ(τ_i) = c_i?"]
        Filter[Filter Correct Only]
    end
    
    subgraph Aggregator [Format Structure]
        Task1[Task 1: Data Analysis]
        Task2[Task 2: Root Cause Analysis]
        Task3[Task 3: Root Cause Identification]
    end
    
    subgraph Output [SFT Data Output]
        HF[(HuggingFace Dataset)]
        JSONL[JSONL Files]
    end
    
    Data --> Sample
    Books --> Agents
    Sample --> Strategy1 & Strategy2
    Strategy1 --> Agent1 & Agent2
    Strategy2 --> Agent3 & Agent4
    Agent1 & Agent2 & Agent3 & Agent4 --> Vote
    Vote --> Filter
    Filter --> Task1
    Task1 --> Task2 --> Task3
    Task3 --> HF & JSONL
```

## New Folder Structure

Create `sft_generator/` at the project root:

```javascript
sft_generator/
├── __init__.py
├── config.py              # Configuration and prompts
├── strategies.py          # Contradiction & Elimination prompting
├── multi_agent.py         # Multi-agent trajectory generation
├── majority_voting.py     # Voting and filtering logic
├── aggregator.py          # 3-task format aggregator
├── exporter.py            # HuggingFace + JSONL export
└── generate_sft.py        # Main entry point
```

## Implementation Details

### 1. Prompting Strategies ([strategies.py](sft_generator/strategies.py))

Based on the paper, implement two distinct prompting approaches:**Contradiction Strategy** (Agent 1-2):

- Instruct agents to find evidence that CONTRADICTS each potential root cause
- Rule out causes by identifying data points that are inconsistent with each hypothesis
- Format: "For each cause C1-C8, find evidence that contradicts it. The cause with the least contradicting evidence is likely correct."

**Elimination Strategy** (Agent 3-4):

- Instruct agents to systematically ELIMINATE causes one by one
- Check each cause against specific thresholds and conditions
- Format: "Systematically check each cause C1-C8 against the data. Eliminate causes that don't match the observed conditions."

### 2. Multi-Agent Generation ([multi_agent.py](sft_generator/multi_agent.py))

- Reuse existing 4 agents from [generate_cot_data.py](generate_cot_data.py) (coverage, interference, mobility, scheduling)
- Agent 1-2: Use contradiction prompting strategy
- Agent 3-4: Use elimination prompting strategy
- Each agent generates independent reasoning trajectories with their domain knowledge from [Telelog/](Telelog/) PDFs

### 3. Majority Voting ([majority_voting.py](sft_generator/majority_voting.py))

Implement the filter: `σ(τ_i) = c_i`

- Extract verdict from each agent's trajectory
- Compare against ground truth `c_i` from dataset
- Only keep trajectories where the predicted answer matches ground truth
- Track statistics: total generated, correct, filtered out

### 4. Aggregator - 3 Task Format ([aggregator.py](sft_generator/aggregator.py))

Format filtered trajectories into structured SFT examples with 3 tasks:

```json
{
  "instruction": "<original question q_i>",
  "output": {
    "task1_data_analysis": "<Extract and summarize key metrics from telemetry>",
    "task2_root_cause_analysis": "<Reasoning chain analyzing each potential cause>", 
    "task3_root_cause_identification": "<Final verdict with explanation>"
  }
}
```

### 5. Export ([exporter.py](sft_generator/exporter.py))

Output both formats:

- **HuggingFace Dataset**: Arrow/Parquet format compatible with `datasets` library
- **JSONL**: One example per line for easy inspection

Output location: `sft_data/` folder

## Key Files to Leverage

- [src/core/agent.py](src/core/agent.py) - Existing Agent class
- [src/cot/collector.py](src/cot/collector.py) - Data collection patterns
- [generate_cot_data.py](generate_cot_data.py) - Agent definitions and dataset loading
- [Telelog/](Telelog/) - Domain knowledge PDFs for each agent

## Usage

```bash
python sft_generator/generate_sft.py --split train --output sft_data/






```