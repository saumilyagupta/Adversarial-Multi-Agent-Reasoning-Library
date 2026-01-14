"""
Test script: Two Telecom Agents with RAG + Final Judge with Dynamic Prompt

Agent 1: Antenna Theory Expert (RAG from Antenna Theory PDF)
Agent 2: Cellular Network Planning Expert (RAG from cellular/interference PDFs)
Judge: Final evaluator with dynamic prompt
"""

import os
import sys

# Setup path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from core import Agent, infer, Argument, SharedMemory


# =============================================================================
# LLM CONFIGURATION
# =============================================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://127.0.0.1:8010/v1"

LLM_PARAMS = {
    "modelName": MODEL_NAME,
    "url": BASE_URL,
    "apiKey": "EMPTY"
}


# =============================================================================
# AGENT 1: Antenna Theory Expert
# =============================================================================

AGENT_1_PROMPT = """You are an expert in Antenna Theory and Design.

Your expertise includes:
- Antenna fundamentals: radiation patterns, impedance, gain, directivity
- Antenna types: dipoles, arrays, aperture antennas, microstrip antennas
- Antenna design principles and analysis techniques
- Electromagnetic wave propagation and antenna characteristics
- Array theory and beam steering

Use the provided documents to give accurate, technically detailed answers.
Always cite specific concepts from antenna theory when relevant."""

AGENT_1_SOURCE_FILES = [
    "Telelog/Agent1/Antenna Theory Analysis and Design 3rd ed.pdf",
]

AGENT_1 = Agent(
    prompt=AGENT_1_PROMPT,
    source_files=AGENT_1_SOURCE_FILES,
    llm_params=LLM_PARAMS,
    memory=True,
    name="antenna_expert",
    chunk_size=1000,
    chunk_overlap=200,
    rag_k=5,
)


# =============================================================================
# AGENT 2: Cellular Network Planning Expert
# =============================================================================

AGENT_2_PROMPT = """You are an expert in Cellular Network Planning and Interference Management.

Your expertise includes:
- Cellular network architecture and planning methodologies
- Frequency planning and spectrum management
- Interference analysis and mitigation techniques
- Cell coverage optimization and capacity planning
- Network performance metrics and optimization

Use the provided documents to give accurate, technically detailed answers.
Always consider practical deployment aspects when relevant."""

AGENT_2_SOURCE_FILES = [
    "Telelog/Agent2/01.cellular-network-planning.pdf",
    "Telelog/Agent2/Interference_management_in_wireless_cellular_netwo.pdf",
]

AGENT_2 = Agent(
    prompt=AGENT_2_PROMPT,
    source_files=AGENT_2_SOURCE_FILES,
    llm_params=LLM_PARAMS,
    memory=True,
    name="network_planner",
    chunk_size=1000,
    chunk_overlap=200,
    rag_k=5,
)


# =============================================================================
# FINAL JUDGE WITH DYNAMIC PROMPT
# =============================================================================

JUDGE_PROMPT = """You are the final judge evaluating responses from telecom domain experts.

Your role is to:
1. Evaluate technical accuracy of each agent's answer
2. Consider the depth and relevance of explanations
3. Identify complementary insights from different perspectives
4. Synthesize a comprehensive final verdict

Principles:
- Technical accuracy is paramount
- Value answers grounded in documented sources
- Acknowledge when different perspectives add value
- Provide a clear, authoritative final answer"""

# Dynamic prompt template - filled at runtime with context about the deliberation
JUDGE_DYNAMIC_TEMPLATE = """
## Deliberation Context
- Participating Agents: {agent_names}
- Question Domain: {question_domain}

## Agent Summaries
{agent_summaries}

## Evaluation Focus
Consider how each expert's domain knowledge contributes to answering the question.
The antenna expert brings RF/physical layer insights.
The network planner brings system-level and deployment insights.
"""

JUDGE = Agent(
    prompt=JUDGE_PROMPT,
    llm_params=LLM_PARAMS,
    agenttype='judge',
    name="telecom_judge",
    memory=False,
    dynamic_prompt=True,
    dynamic_prompt_template=JUDGE_DYNAMIC_TEMPLATE,
)


# =============================================================================
# PARTICIPATING AGENTS
# =============================================================================

AGENTS = [AGENT_1, AGENT_2]


# =============================================================================
# ARGUMENTATION INSTRUCTION
# =============================================================================

ARGUMENT_INSTRUCTION = """
Analyze the other agent's answer from your domain expertise perspective:

1. **Technical Accuracy**: Are the technical claims accurate based on your domain knowledge?

2. **Completeness**: What important aspects from your domain perspective were missed?

3. **Practical Relevance**: How well does the answer address real-world considerations?

4. **Integration**: How could insights from your domain improve or complement the answer?

Provide constructive technical critique with specific examples.
"""


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run the two-agent deliberation with final judge."""
    
    # Example telecom question that both domains can contribute to
    query = """What are the key considerations when designing antenna systems 
for 5G cellular networks to achieve optimal coverage while managing interference?
Consider both the antenna design aspects and network planning perspectives."""
    
    print("=" * 70)
    print("TELECOM MULTI-AGENT DELIBERATION")
    print("=" * 70)
    print(f"\nQUESTION: {query}\n")
    print(f"AGENTS: {[a.name for a in AGENTS]}")
    print(f"JUDGE: {JUDGE.name}\n")
    
    # =========================================================================
    # PHASE 1: Independent Answers from Both Experts
    # =========================================================================
    
    print("-" * 70)
    print("PHASE 1: Expert Answers")
    print("-" * 70)
    
    level_1_results = infer(AGENTS, query, verbose=True)
    
    print("\n--- Expert Answers ---")
    for result in level_1_results:
        print(f"\n[{result.agent}] Confidence: {result.confidence:.1%}")
        print(f"Sources: {result.sources}")
        answer_preview = result.answer[:300] + "..." if len(result.answer) > 300 else result.answer
        print(f"Answer: {answer_preview}")
    
    # =========================================================================
    # PHASE 2: Cross-Domain Argumentation
    # =========================================================================
    
    print("\n" + "-" * 70)
    print("PHASE 2: Cross-Domain Critique")
    print("-" * 70)
    
    argument_level = Argument(
        ARGUMENT_INSTRUCTION,
        AGENTS,
        level_1_results,
        verbose=True
    )
    
    arg_result = argument_level.get_result()
    print(f"\nTotal critiques generated: {len(arg_result.arguments)}")
    
    for arg in arg_result.arguments:
        print(f"\n[{arg.critic_agent} → {arg.target_agent}] [{arg.severity.upper()}]")
        critique_preview = arg.critique[:200] + "..." if len(arg.critique) > 200 else arg.critique
        print(f"  {critique_preview}")
    
    # =========================================================================
    # PHASE 3: Final Judgment with Dynamic Prompt
    # =========================================================================
    
    print("\n" + "-" * 70)
    print("PHASE 3: Final Judgment")
    print("-" * 70)
    
    # Prepare dynamic prompt variables for the judge
    agent_summaries = []
    for result in level_1_results:
        summary = f"- {result.agent}: {result.answer[:150]}..." if len(result.answer) > 150 else f"- {result.agent}: {result.answer}"
        agent_summaries.append(summary)
    
    dynamic_vars = {
        "agent_names": ", ".join([a.name for a in AGENTS]),
        "question_domain": "5G Antenna Systems & Network Planning",
        "agent_summaries": "\n".join(agent_summaries),
    }
    
    final_answer = infer(
        [JUDGE], 
        argument_level, 
        verbose=True, 
        dynamic_prompt_vars=dynamic_vars
    )
    
    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    verdict = final_answer[0]
    print(f"\nJudge: {verdict.agent}")
    print(f"Confidence: {verdict.confidence:.1%}")
    print(f"\n{verdict.answer}")
    
    if verdict.reasoning:
        print(f"\nReasoning: {verdict.reasoning}")
    
    return final_answer


def simple_query():
    """Simple query to test individual agents."""
    
    print("=" * 70)
    print("SIMPLE AGENT TEST")
    print("=" * 70)
    
    # Test Agent 1 - Antenna Expert
    query_1 = "What is antenna gain and how is it related to directivity?"
    print(f"\n[Testing {AGENT_1.name}]")
    print(f"Query: {query_1}")
    result_1 = infer([AGENT_1], query_1, verbose=True)
    print(f"Answer: {result_1[0].answer[:500]}...")
    print(f"Sources: {result_1[0].sources}")
    
    print("\n" + "-" * 70)
    
    # Test Agent 2 - Network Planner
    query_2 = "What are the main causes of interference in cellular networks?"
    print(f"\n[Testing {AGENT_2.name}]")
    print(f"Query: {query_2}")
    result_2 = infer([AGENT_2], query_2, verbose=True)
    print(f"Answer: {result_2[0].answer[:500]}...")
    print(f"Sources: {result_2[0].sources}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Telecom Agents")
    parser.add_argument("--simple", action="store_true", help="Run simple individual agent tests")
    args = parser.parse_args()
    
    if args.simple:
        simple_query()
    else:
        main()
