"""
SFT Data Generator - Multi-agent pipeline for generating Supervised Fine-Tuning data.

Based on the TeleLogs paper (Fig. 3): SFT Data generation pipeline.
Uses contradiction and elimination prompting strategies with majority voting.
"""

from .config import SFTConfig, LLM_PARAMS
from .strategies import ContradictionStrategy, EliminationStrategy
from .multi_agent import MultiAgentGenerator
from .majority_voting import MajorityVoting
from .aggregator import TaskAggregator
from .exporter import SFTExporter

__all__ = [
    "SFTConfig",
    "LLM_PARAMS",
    "ContradictionStrategy",
    "EliminationStrategy",
    "MultiAgentGenerator",
    "MajorityVoting",
    "TaskAggregator",
    "SFTExporter",
]





