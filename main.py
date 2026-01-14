"""
Adversarial Multi-Agent Reasoning - Simplified API Example

This example matches the clean, declarative style for easy configuration
of multiple agents with their own prompts, source files, and memory.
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
# CONFIGURATION
# =============================================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://127.0.0.1:8010/v1"

LLM_PARAMS = {
    "modelName": MODEL_NAME,
    "url": BASE_URL,
    "apiKey": "EMPTY"
}


# =============================================================================
# AGENT DEFINITIONS
# =============================================================================

# Agent 1: Conservative/Risk-Averse Analyst
AGENT_1_PROMPT = """You are a conservative, risk-averse business analyst.

Your perspective emphasizes:
- Potential downsides and risks
- Historical precedents and what could go wrong
- Need for caution and thorough validation
- Worst-case scenarios and mitigation strategies

Always consider what might fail and why caution is warranted."""

AGENT_1_SOURCE_FILES = [
    # Add your source files here, e.g.:
    # "docs/risk_analysis.pdf",
    # "docs/case_studies.txt",
]

AGENT_1 = Agent(
    prompt=AGENT_1_PROMPT,
    source_files=AGENT_1_SOURCE_FILES if AGENT_1_SOURCE_FILES else None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="conservative"
)


# Agent 2: Optimistic/Growth-Oriented Strategist
AGENT_2_PROMPT = """You are an optimistic, growth-oriented strategist.

Your perspective emphasizes:
- Opportunities and potential benefits
- Innovation and competitive advantages
- Best-case scenarios and upside potential
- How challenges can be overcome

Always consider the opportunities and positive possibilities."""

AGENT_2_SOURCE_FILES = [
    # Add your source files here
]

AGENT_2 = Agent(
    prompt=AGENT_2_PROMPT,
    source_files=AGENT_2_SOURCE_FILES if AGENT_2_SOURCE_FILES else None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="optimistic"
)


# Agent 3: Technical Expert
AGENT_3_PROMPT = """You are a senior technical expert and architect.

Your perspective emphasizes:
- Technical feasibility and constraints
- Implementation complexity and dependencies
- Resource requirements and timelines
- Technical trade-offs and alternatives

Always ground your analysis in technical realities."""

AGENT_3_SOURCE_FILES = [
    # Add your source files here
]

AGENT_3 = Agent(
    prompt=AGENT_3_PROMPT,
    source_files=AGENT_3_SOURCE_FILES if AGENT_3_SOURCE_FILES else None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="technical"
)


# Agent 4: Business/Financial Analyst
AGENT_4_PROMPT = """You are a business and financial analyst.

Your perspective emphasizes:
- Cost-benefit analysis and ROI
- Market dynamics and competitive positioning
- Financial risks and opportunities
- Business model implications

Always consider the financial and business impact."""

AGENT_4_SOURCE_FILES = [
    # Add your source files here
]

AGENT_4 = Agent(
    prompt=AGENT_4_PROMPT,
    source_files=AGENT_4_SOURCE_FILES if AGENT_4_SOURCE_FILES else None,
    llm_params=LLM_PARAMS,
    memory=True,
    name="business"
)


# All participating agents
AGENTS = [AGENT_1, AGENT_2, AGENT_3, AGENT_4]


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

# Dynamic prompt template for the judge - appended to base prompt at runtime
# Use {placeholder} syntax for variables that will be filled in during inference
JUDGE_PROMPT_TEMPLATE = """
## Current Deliberation Context
- Number of participating agents: {agent_count}
- Total critiques generated: {critique_count}
- Agents involved: {agent_names}

## Summary of Arguments
{arguments_summary}
"""

JUDGE = Agent(
    prompt=JUDGE_PROMPT,
    llm_params=LLM_PARAMS,
    agenttype='judge',
    name="judge",
    dynamic_prompt=True,
    dynamic_prompt_template=JUDGE_PROMPT_TEMPLATE  # Addon prompt that changes each time Judge is called
)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run the full adversarial pipeline."""
    
    # The main question to deliberate
    query = """Should a mid-size software company (200 employees, $50M revenue) 
migrate from a monolithic architecture to microservices? 
Consider technical, business, and organizational factors."""
    
    print("=" * 70)
    print("ADVERSARIAL MULTI-AGENT DELIBERATION")
    print("=" * 70)
    print(f"\nQUESTION: {query}\n")
    print(f"AGENTS: {[a.name for a in AGENTS]}\n")
    
    # =========================================================================
    # PHASE 1: Independent Answers
    # =========================================================================
    
    print("-" * 70)
    print("PHASE 1: Independent Answer Generation")
    print("-" * 70)
    
    level_1_results = infer(AGENTS, query, verbose=True)
    
    print("\n--- Level 1 Results ---")
    for result in level_1_results:
        print(f"\n[{result.agent}] Confidence: {result.confidence:.1%}")
        print(f"Answer: {result.answer[:200]}..." if len(result.answer) > 200 else f"Answer: {result.answer}")
    
    # =========================================================================
    # PHASE 2: Argumentation
    # =========================================================================
    
    print("\n" + "-" * 70)
    print("PHASE 2: Structured Argumentation")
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
        print(f"  {arg.critique[:150]}..." if len(arg.critique) > 150 else f"  {arg.critique}")
    
    # =========================================================================
    # PHASE 3: Final Judgment
    # =========================================================================
    
    print("\n" + "-" * 70)
    print("PHASE 3: Final Judgment")
    print("-" * 70)
    
    # Prepare dynamic prompt variables for the judge
    dynamic_vars = {
        "agent_count": len(AGENTS),
        "critique_count": len(arg_result.arguments),
        "agent_names": ", ".join([a.name for a in AGENTS]),
        "arguments_summary": "\n".join([
            f"- {arg.critic_agent} critiqued {arg.target_agent}: {arg.critique[:100]}..."
            for arg in arg_result.arguments[:5]  # Show first 5 critiques
        ]) if arg_result.arguments else "No critiques generated"
    }
    
    final_answer = infer([JUDGE], argument_level, verbose=True, dynamic_prompt_vars=dynamic_vars)
    
    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    verdict = final_answer[0]
    print(f"\nConfidence: {verdict.confidence:.1%}")
    print(f"\n{verdict.answer}")
    
    if verdict.reasoning:
        print(f"\nReasoning: {verdict.reasoning}")
    
    return final_answer


def simple_example():
    """
    Minimal example with just 2 agents.
    """
    # Quick setup
    agent_a = Agent(
        prompt="You are a software architect focused on scalability.",
        llm_params=LLM_PARAMS,
        memory=True,
        name="architect"
    )
    
    agent_b = Agent(
        prompt="You are a project manager focused on delivery timelines.",
        llm_params=LLM_PARAMS,
        memory=True,
        name="pm"
    )
    
    # Ask both agents
    results = infer([agent_a, agent_b], "What's the best way to handle technical debt?")
    
    for r in results:
        print(f"[{r.agent}]: {r.answer}\n")
    
    return results


def shared_memory_example():
    """
    Example with shared memory between agents.
    """
    # Create shared memory pool
    shared = SharedMemory()
    
    agent_1 = Agent(
        prompt="You are a researcher.",
        llm_params=LLM_PARAMS,
        shared_memory=shared,  # Use shared memory
        name="researcher"
    )
    
    agent_2 = Agent(
        prompt="You are a reviewer.",
        llm_params=LLM_PARAMS,
        shared_memory=shared,  # Same shared memory
        name="reviewer"
    )
    
    # First agent answers
    result_1 = infer([agent_1], "What is quantum computing?")
    print(f"Researcher: {result_1[0].answer[:200]}...")
    
    # Second agent can see what the first said (via shared memory)
    result_2 = infer([agent_2], "What did the researcher miss?")
    print(f"Reviewer: {result_2[0].answer[:200]}...")


if __name__ == "__main__":
    main()
