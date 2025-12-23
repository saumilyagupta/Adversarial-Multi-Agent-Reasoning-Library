"""
COT Data Generation Example

This script demonstrates how to use the COT collector to generate
rich Chain-of-Thought training data from the adversarial pipeline.
"""

import os
import sys

# Setup path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from core import Agent, infer, Argument
from cot import COTCollector, COTExporter


# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://127.0.0.1:8010/v1"

LLM_PARAMS = {
    "modelName": MODEL_NAME,
    "url": BASE_URL,
    "apiKey": "EMPTY"
}

# Output directory for COT data
COT_OUTPUT_DIR = "./cot_data/"


# =============================================================================
# AGENT DEFINITIONS
# =============================================================================

AGENT_1_PROMPT = """You are a conservative, risk-averse business analyst.

Your perspective emphasizes:
- Potential downsides and risks
- Historical precedents and what could go wrong
- Need for caution and thorough validation
- Worst-case scenarios and mitigation strategies

Always consider what might fail and why caution is warranted."""

AGENT_1 = Agent(
    prompt=AGENT_1_PROMPT,
    source_files=None,  # Add files here if needed
    llm_params=LLM_PARAMS,
    memory=True,
    name="conservative"
)

AGENT_2_PROMPT = """You are an optimistic, growth-oriented strategist.

Your perspective emphasizes:
- Opportunities and potential benefits
- Innovation and competitive advantages
- Best-case scenarios and upside potential
- How challenges can be overcome

Always consider the opportunities and positive possibilities."""

AGENT_2 = Agent(
    prompt=AGENT_2_PROMPT,
    source_files=None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="optimistic"
)

AGENT_3_PROMPT = """You are a senior technical expert and architect.

Your perspective emphasizes:
- Technical feasibility and constraints
- Implementation complexity and dependencies
- Resource requirements and timelines
- Technical trade-offs and alternatives

Always ground your analysis in technical realities."""

AGENT_3 = Agent(
    prompt=AGENT_3_PROMPT,
    source_files=None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="technical"
)

AGENTS = [AGENT_1, AGENT_2, AGENT_3]


# =============================================================================
# ARGUMENTATION RULES
# =============================================================================

ARGUMENT_INSTRUCTION = """
Analyze the other agents' answers critically. For each answer you critique:

1. **Logical Consistency**: Are there any logical fallacies, contradictions, or unsupported leaps in reasoning?

2. **Factual Accuracy**: Are all claims accurate? Are there any errors or misleading statements?

3. **Completeness**: What important considerations, edge cases, or stakeholders were overlooked?

4. **Assumptions**: What hidden assumptions were made? Are they valid?

Be specific, provide evidence, and rate the severity of each issue (low/medium/high/critical).
"""


# =============================================================================
# JUDGE CONFIGURATION
# =============================================================================

JUDGE_PROMPT = """You are the final judge and decision-maker in this deliberation.

Your role is to:
1. Evaluate all answers from the participating agents
2. Consider all critiques and counter-arguments
3. Validate or reject each critique with reasoning
4. Synthesize the best elements from multiple answers
5. Produce a final, authoritative verdict

Principles:
- Be fair but decisive
- Quality over consensus - don't just average opinions
- Acknowledge genuine uncertainty where it exists
- Your reasoning must be transparent and well-supported

Produce a final answer that is better than any individual response."""

JUDGE = Agent(
    prompt=JUDGE_PROMPT,
    llm_params=LLM_PARAMS,
    agenttype='judge',
    name="judge"
)


# =============================================================================
# COT DATA GENERATION
# =============================================================================

def generate_cot_data(queries: list[str], output_dir: str = COT_OUTPUT_DIR):
    """
    Generate COT data for multiple queries.
    
    Args:
        queries: List of questions to process
        output_dir: Directory to save COT data
    """
    # Initialize collector
    collector = COTCollector(model_name=MODEL_NAME)
    
    print(f"Processing {len(queries)} queries for COT data generation...")
    print(f"Output directory: {output_dir}\n")
    
    # Process each query
    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] Processing: {query[:80]}...")
        
        try:
            # Run pipeline with collector
            result = collector.run(
                agents=AGENTS,
                query=query,
                argument_instruction=ARGUMENT_INSTRUCTION,
                judge=JUDGE,
                verbose=False,  # Set to True for detailed progress
            )
            
            print(f"  ✓ Collected COT data (ID: {collector.get_last_record().id})")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            continue
    
    # Export all records
    records = collector.get_records()
    
    if not records:
        print("\nNo records collected. Exiting.")
        return
    
    print(f"\n{'='*70}")
    print(f"Exporting {len(records)} COT records...")
    print(f"{'='*70}\n")
    
    # Export in all formats and structures
    created_files = COTExporter.export_all(
        records=records,
        output_dir=output_dir,
        formats=["jsonl", "json", "parquet"],
        include_all_structures=True,
    )
    
    print(f"\n{'='*70}")
    print("Export Summary:")
    print(f"{'='*70}")
    
    for fmt, files in created_files.items():
        print(f"\n{fmt.upper()}:")
        for filepath in files:
            print(f"  - {filepath}")
    
    # Also export combined format
    print(f"\n{'='*70}")
    print("Exporting combined structures...")
    print(f"{'='*70}\n")
    
    combined_files = COTExporter.export_combined(
        records=records,
        output_dir=output_dir,
        formats=["jsonl", "json", "parquet"],
    )
    
    for fmt, filepath in combined_files.items():
        print(f"Combined {fmt.upper()}: {filepath}")
    
    print(f"\n{'='*70}")
    print(f"✓ COT data generation complete!")
    print(f"  Total records: {len(records)}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*70}")


def main():
    """Main function with example queries."""
    
    # Example queries for COT data generation
    queries = [
        "Should a mid-size software company migrate from monolith to microservices?",
        "What are the trade-offs between using SQL vs NoSQL databases?",
        "Is it better to build or buy a custom analytics platform?",
        "What factors should be considered when choosing a cloud provider?",
        "Should a startup prioritize speed or code quality?",
    ]
    
    # Generate COT data
    generate_cot_data(queries, output_dir=COT_OUTPUT_DIR)


def single_query_example():
    """Example with a single query."""
    collector = COTCollector(model_name=MODEL_NAME)
    
    query = "What are the key considerations for implementing a CI/CD pipeline?"
    
    print(f"Processing query: {query}\n")
    
    result = collector.run(
        agents=AGENTS,
        query=query,
        argument_instruction=ARGUMENT_INSTRUCTION,
        judge=JUDGE,
        verbose=True,
    )
    
    # Get the record
    record = collector.get_last_record()
    
    print(f"\n{'='*70}")
    print("COT Record Summary:")
    print(f"{'='*70}")
    print(f"ID: {record.id}")
    print(f"Query: {record.query}")
    print(f"Agents: {len(record.agents)}")
    print(f"Critiques: {len(record.critiques)}")
    print(f"Duration: {record.metadata.get('duration_ms', 0)}ms")
    
    # Export single record
    COTExporter.export_all(
        records=[record],
        output_dir="./cot_data/single/",
        formats=["jsonl", "json"],
    )
    
    print("\n✓ Single record exported!")


if __name__ == "__main__":
    main()

