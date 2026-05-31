"""
Core module for the adversarial multi-agent API.

Example:
    from amar.providers import OpenAIProvider
    from amar.core.agent import Agent
    from amar.core.inference import infer
    from amar.core.argument import run_argument

    provider = OpenAIProvider(
        model="Qwen/Qwen2.5-7B-Instruct",
        base_url="http://127.0.0.1:8010/v1",
        api_key="EMPTY",
    )

    agents = [
        Agent(prompt="You are a conservative analyst.", provider=provider, name="cons"),
        Agent(prompt="You are an optimistic strategist.", provider=provider, name="opt"),
    ]

    # Phase 1: independent answers
    answers = infer(agents, "Should we migrate to microservices?", seed=0)

    # Phase 2: structured argument (returns list[Critique])
    critiques = run_argument(agents, answers, seed=0)

    print(answers.best().raw_answer)
"""

from .memory import Memory, SharedMemory
from .agent import Agent
from .inference import infer, InferenceResults
from .argument import run_argument, DEFAULT_RULES

__all__ = [
    # Core classes
    "Agent",
    "Memory",
    "SharedMemory",
    # Inference
    "infer",
    "InferenceResults",
    # Argumentation
    "run_argument",
    "DEFAULT_RULES",
]


