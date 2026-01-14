"""
Core module for the simplified adversarial multi-agent API.

Example:
    from src.core import Agent, infer, Argument, SharedMemory
    
    LLM_PARAMS = {
        "modelName": "Qwen/Qwen2.5-7B-Instruct",
        "url": "http://127.0.0.1:8010/v1",
        "apiKey": "EMPTY"
    }
    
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
    
    # Argumentation phase
    argument = Argument("Critique each other...", [AGENT_1, AGENT_2], results)
    
    # Judge
    JUDGE = Agent(prompt="You are the judge...", llm_params=LLM_PARAMS, agenttype='judge')
    final = infer([JUDGE], argument)
"""

from .memory import Memory, SharedMemory
from .agent import Agent
from .inference import infer, InferenceResult, InferenceResults
from .argument import Argument, ArgumentResult, ArgumentEntry

__all__ = [
    # Core classes
    "Agent",
    "Memory",
    "SharedMemory",
    # Inference
    "infer",
    "InferenceResult",
    "InferenceResults",
    # Argumentation
    "Argument",
    "ArgumentResult",
    "ArgumentEntry",
]


