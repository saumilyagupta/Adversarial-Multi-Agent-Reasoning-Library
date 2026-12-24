"""Adversarial Multi-Agent Reasoning Library."""

from amar.core import Agent, Budget, Debate, DebateRun, Judge, critic_panel
from amar.providers import LLMProvider, OpenAIProvider, ProviderError

__version__ = "0.2.0"

__all__ = [
    "Agent",
    "Budget",
    "Debate",
    "DebateRun",
    "Judge",
    "LLMProvider",
    "OpenAIProvider",
    "ProviderError",
    "critic_panel",
]
