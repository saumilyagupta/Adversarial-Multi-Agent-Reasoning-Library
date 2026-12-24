"""The reasoning engine. `Debate` runs the whole loop; the other names are its parts."""

from .agent import Agent, critic_panel
from .argument import ArgumentResults, run_argument
from .calls import Budget, BudgetExceeded, CallLog, CallRecord
from .debate import Debate, DebateRound, DebateRun
from .inference import InferenceResults, infer
from .judge import Judge
from .memory import Memory, SharedMemory
from .prompts import DEFAULT_RULES

__all__ = [
    "DEFAULT_RULES",
    "Agent",
    "ArgumentResults",
    "Budget",
    "BudgetExceeded",
    "CallLog",
    "CallRecord",
    "Debate",
    "DebateRound",
    "DebateRun",
    "InferenceResults",
    "Judge",
    "Memory",
    "SharedMemory",
    "critic_panel",
    "infer",
    "run_argument",
]
