"""Synchronous inference over a list of agents. (Async deferred to Phase 1.)"""

from typing import Union
from dataclasses import dataclass, field

from amar.io.schemas import AgentAnswer
from amar.providers.base import ProviderError
from amar.observability.logging import get_logger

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
        live = [r for r in self.results if not r.failed]
        if not live:
            raise ValueError("No successful results")
        return max(live, key=lambda r: r.confidence)


def infer(agents: list, query: str, context: str = "", *, seed=None) -> InferenceResults:
    out = InferenceResults(query=query)
    for agent in agents:
        try:
            out.results.append(agent.answer(query, context=context, seed=seed))
        except ProviderError as e:
            logger.warning("[%s] provider failed: %s", agent.name, e)
            out.results.append(AgentAnswer(
                agent_id=agent.name, raw_answer=f"Error: {e}",
                confidence=0.0, failed=True,
            ))
    return out
