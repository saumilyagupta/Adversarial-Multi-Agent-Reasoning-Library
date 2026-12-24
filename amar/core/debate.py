"""Debate: the whole loop in one call, with a complete trace."""

from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel, Field

from amar.core.agent import Agent, require_unique_names
from amar.core.argument import run_argument
from amar.core.calls import Budget, CallLog, CallRecord
from amar.core.inference import InferenceResults, infer
from amar.core.judge import Judge
from amar.core.parallel import DEFAULT_MAX_WORKERS, map_ordered
from amar.core.prompts import DEFAULT_RULES
from amar.io.schemas import AgentAnswer, Critique, CritiqueReport, Revision, Verdict
from amar.observability.logging import get_logger
from amar.providers.base import ProviderError, Usage

logger = get_logger("debate")


class DebateRound(BaseModel):
    reports: list[CritiqueReport] = Field(default_factory=list)
    revisions: list[Revision] = Field(default_factory=list)

    @property
    def critiques(self) -> list[Critique]:
        return [c for r in self.reports for c in r.critiques]


class DebateRun(BaseModel):
    """Everything that happened. `calls` holds full prompts and replies, so a
    saved run contains any private text that was in them."""

    query: str
    seed: Optional[int] = None
    initial_answers: list[AgentAnswer]
    rounds: list[DebateRound] = Field(default_factory=list)
    final_answers: list[AgentAnswer]
    verdict: Verdict
    calls: list[CallRecord] = Field(default_factory=list)
    budget_exhausted: bool = False

    @property
    def critiques(self) -> list[Critique]:
        return [c for r in self.rounds for c in r.critiques]

    @property
    def usage(self) -> Usage:
        return Usage(
            sum(c.prompt_tokens for c in self.calls), sum(c.completion_tokens for c in self.calls)
        )

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DebateRun":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class Debate:
    """Independent answers, then rounds of critique and revision, then a judge.

    By default the agents critique each other. Pass `critics` to use separate
    reviewers. `rounds=0` goes straight from the answers to the judge.
    """

    def __init__(
        self,
        agents: list[Agent],
        judge: Judge,
        *,
        critics: Optional[list[Agent]] = None,
        rounds: int = 1,
        rules: str = DEFAULT_RULES,
        budget: Optional[Budget] = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
    ):
        if not agents:
            raise ValueError("A debate needs at least one agent")
        if rounds < 0:
            raise ValueError("rounds cannot be negative")
        if rounds and critics is None and len(agents) < 2:
            raise ValueError("One agent cannot critique itself; add agents or pass critics")
        require_unique_names([p.name for p in [*agents, *(critics or []), judge]])
        self.agents = agents
        self.judge = judge
        self.critics = agents if critics is None else critics
        self.rounds = rounds
        self.rules = rules
        self.budget = budget
        self.max_workers = max_workers

    def run(self, query: str, *, seed: Optional[int] = None) -> DebateRun:
        """Run the debate. Failed model calls are recorded in the result, not raised."""
        log = CallLog(self.budget)
        initial = infer(
            self.agents, query, seed=seed, max_workers=self.max_workers, log=log, remember=False
        )
        current, rounds = initial, []
        for number in range(1, self.rounds + 1):
            if log.budget_exhausted:
                break
            this_round = self._round(number, current, seed, log)
            rounds.append(this_round)
            revised = {r.agent_id: r.answer for r in this_round.revisions}
            current = InferenceResults(query, [revised.get(a.agent_id, a) for a in current])
            if not any(r.changed for r in this_round.revisions):
                break  # another round would review the same answers again

        verdict = self.judge.decide(
            query,
            current,
            [c for r in rounds for c in r.critiques],
            [resp for r in rounds for rev in r.revisions for resp in rev.responses],
            seed=seed,
            log=log,
        )
        for agent, answer in zip(self.agents, current, strict=True):
            agent.remember(query, answer)
        return DebateRun(
            query=query,
            seed=seed,
            initial_answers=initial.results,
            rounds=rounds,
            final_answers=current.results,
            verdict=verdict,
            calls=log.records,
            budget_exhausted=log.budget_exhausted,
        )

    def _round(
        self, number: int, current: InferenceResults, seed: Optional[int], log: CallLog
    ) -> DebateRound:
        argument = run_argument(
            self.critics,
            current,
            self.rules,
            seed=seed,
            max_workers=self.max_workers,
            log=log,
            id_prefix=f"R{number}-C",
        )

        def revise(job: tuple[Agent, AgentAnswer]) -> Revision:
            agent, answer = job
            try:
                return agent.revise(
                    current.query, answer, argument.for_target(agent.name), seed=seed, log=log
                )
            except ProviderError as e:
                logger.warning("[%s] revision failed: %s", agent.name, e)
                return Revision(agent_id=agent.name, answer=answer, failed=True, error=str(e))

        jobs = [(a, ans) for a, ans in zip(self.agents, current, strict=True) if argument.for_target(a.name)]
        return DebateRound(
            reports=argument.reports, revisions=map_ordered(revise, jobs, self.max_workers)
        )
