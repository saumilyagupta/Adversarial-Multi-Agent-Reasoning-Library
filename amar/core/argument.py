"""Structured adversarial argument phase. Each agent critiques the others."""

from amar.io.schemas import Critique
from amar.core.inference import InferenceResults
from amar.providers.base import ProviderError
from amar.observability.logging import get_logger

logger = get_logger("argument")

DEFAULT_RULES = (
    "Analyze the answer critically. Identify logical issues, factual problems, "
    "or missing considerations. Be specific and provide evidence."
)


def run_argument(agents: list, prior: InferenceResults, rules: str = DEFAULT_RULES,
                 *, topic: str = "", seed=None) -> list[Critique]:
    """Each agent critiques every OTHER agent's answer. Returns flat critique list."""
    critiques: list[Critique] = []
    for agent in agents:
        for target in prior:
            if target.agent_id == agent.name or target.failed:
                continue
            try:
                critiques.append(
                    agent.critique(target, rules, topic=topic or prior.query, seed=seed)
                )
            except ProviderError as e:
                logger.warning("[%s] critique failed: %s", agent.name, e)
    return critiques
