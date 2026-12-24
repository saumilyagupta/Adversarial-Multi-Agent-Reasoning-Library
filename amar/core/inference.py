"""Independent answers from a list of agents."""

from dataclasses import dataclass, field
from typing import Optional, Union

from amar.core.agent import Agent, require_unique_names
from amar.core.calls import CallLog
from amar.core.parallel import DEFAULT_MAX_WORKERS, map_ordered
from amar.io.schemas import AgentAnswer
from amar.observability.logging import get_logger
from amar.providers.base import ProviderError

logger = get_logger("inference")


@dataclass
class InferenceResults:
    query: str
    results: list[AgentAnswer] = field(default_factory=list)

    def __getitem__(self, key: Union[int, str]) -> AgentAnswer:
        if isinstance(key, int):
            return self.results[key]
        for r in self.results:
            if r.agent_id == key:
                return r
        raise KeyError(f"No result for agent '{key}'")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def best(self) -> AgentAnswer:
        """The answer with the highest self-reported confidence.

        Models' stated confidence is poorly calibrated, so treat this as a
        convenience and not as a way to pick the correct answer.
        """
        live = [r for r in self.results if not r.failed]
        if not live:
            raise ValueError("No successful results")
        return max(live, key=lambda r: r.confidence)


def infer(
    agents: list[Agent],
    query: str,
    context: str = "",
    *,
    seed: Optional[int] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    log: Optional[CallLog] = None,
    remember: bool = True,
) -> InferenceResults:
    """Ask every agent the same question, concurrently.

    Memory is read before any agent starts and written after all have finished,
    so agents that share a memory pool still answer independently.
    """
    require_unique_names(a.name for a in agents)
    jobs = [(agent, agent.memory_context()) for agent in agents]

    def run(job: tuple[Agent, str]) -> AgentAnswer:
        agent, history = job
        try:
            return agent.answer(
                query, context, seed=seed, log=log, memory_context=history, remember=False
            )
        except ProviderError as e:
            logger.warning("[%s] answer failed: %s", agent.name, e)
            return AgentAnswer(
                agent_id=agent.name, raw_answer=f"Error: {e}", confidence=0.0, failed=True
            )

    results = InferenceResults(query, map_ordered(run, jobs, max_workers))
    if remember:
        for agent, result in zip(agents, results, strict=True):
            agent.remember(query, result)
    return results
