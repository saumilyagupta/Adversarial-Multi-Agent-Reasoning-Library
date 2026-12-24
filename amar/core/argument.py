"""Critique phase: critics review every answer they did not write."""

from dataclasses import dataclass, field
from typing import Optional

from amar.core.agent import Agent, require_unique_names
from amar.core.calls import CallLog
from amar.core.inference import InferenceResults
from amar.core.parallel import DEFAULT_MAX_WORKERS, map_ordered
from amar.core.prompts import DEFAULT_RULES
from amar.io.schemas import AgentAnswer, Critique, CritiqueReport
from amar.observability.logging import get_logger
from amar.providers.base import ProviderError

logger = get_logger("argument")


@dataclass
class ArgumentResults:
    """Iterates over critiques. `reports` also shows which reviews found
    nothing and which failed."""

    reports: list[CritiqueReport] = field(default_factory=list)

    @property
    def critiques(self) -> list[Critique]:
        return [c for r in self.reports for c in r.critiques]

    @property
    def failures(self) -> list[CritiqueReport]:
        return [r for r in self.reports if r.failed]

    def for_target(self, agent_id: str) -> list[Critique]:
        return [c for c in self.critiques if c.target_agent_id == agent_id]

    def __iter__(self):
        return iter(self.critiques)

    def __len__(self) -> int:
        return len(self.critiques)

    def __getitem__(self, index: int) -> Critique:
        return self.critiques[index]


def _number(reports: list[CritiqueReport], prefix: str) -> list[CritiqueReport]:
    """Give critiques ids that are unique across the phase."""
    numbered, n = [], 0
    for report in reports:
        critiques = []
        for critique in report.critiques:
            n += 1
            critiques.append(critique.model_copy(update={"id": f"{prefix}{n}"}))
        numbered.append(report.model_copy(update={"critiques": critiques}))
    return numbered


def run_argument(
    critics: list[Agent],
    prior: InferenceResults,
    rules: str = DEFAULT_RULES,
    *,
    seed: Optional[int] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    log: Optional[CallLog] = None,
    id_prefix: str = "C",
) -> ArgumentResults:
    """Each critic reviews each successful answer except its own.

    Pass the answering agents to have peers review each other, or separate
    critics such as `critic_panel()`.
    """
    require_unique_names(c.name for c in critics)
    jobs = [(c, t) for c in critics for t in prior if t.agent_id != c.name and not t.failed]

    def run(job: tuple[Agent, AgentAnswer]) -> CritiqueReport:
        critic, target = job
        try:
            return critic.critique(prior.query, target, rules, seed=seed, log=log)
        except ProviderError as e:
            logger.warning("[%s] critique failed: %s", critic.name, e)
            return CritiqueReport(
                critic_agent_id=critic.name,
                target_agent_id=target.agent_id,
                failed=True,
                error=str(e),
            )

    return ArgumentResults(_number(map_ordered(run, jobs, max_workers), id_prefix))
