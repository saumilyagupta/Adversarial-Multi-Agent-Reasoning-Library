"""Judge: rules on every critique and gives the final answer."""

from typing import Iterable, Optional

from amar.core.agent import format_answer, format_critique
from amar.core.calls import CallLog, ask
from amar.core.prompts import DEFAULT_JUDGE_PROMPT, VERDICT_FORMAT, build_messages
from amar.io.parsing import ParseError
from amar.io.schemas import (
    AgentAnswer,
    Critique,
    CritiqueResponse,
    ResponseDecision,
    Ruling,
    RulingDecision,
    Verdict,
    VerdictDraft,
)
from amar.observability.logging import get_logger
from amar.providers.base import LLMProvider, ProviderError

logger = get_logger("judge")


class Judge:
    def __init__(
        self,
        provider: LLMProvider,
        prompt: str = DEFAULT_JUDGE_PROMPT,
        *,
        name: str = "judge",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.name = name
        self.prompt = prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._provider = provider

    @property
    def model(self) -> Optional[str]:
        return getattr(self._provider, "model", None)

    def decide(
        self,
        query: str,
        answers: Iterable[AgentAnswer],
        critiques: Iterable[Critique] = (),
        responses: Iterable[CritiqueResponse] = (),
        *,
        seed: Optional[int] = None,
        log: Optional[CallLog] = None,
    ) -> Verdict:
        """Return a Verdict. A failure is reported in it (`failed`, `error`)
        and never raised, so that earlier work in a run is not lost.

        Answers are shown to the model by number, without agent names.
        """
        live = [a for a in answers if not a.failed]
        critiques = list(critiques)
        if not live:
            return _failed(query, critiques, "no successful answers to judge")
        messages = build_messages(
            self.prompt, "", VERDICT_FORMAT, _blocks(query, live, critiques, responses)
        )
        options = {"temperature": self.temperature, "max_tokens": self.max_tokens, "seed": seed}
        try:
            draft = ask(
                log or CallLog(),
                self._provider,
                messages,
                VerdictDraft,
                agent=self.name,
                phase="judge",
                options=options,
                final=True,
            )
        except (ProviderError, ParseError) as e:
            logger.warning("[%s] verdict failed: %s", self.name, e)
            return _failed(query, critiques, str(e))

        numbers = sorted({n for n in draft.contributing_answers if 1 <= n <= len(live)})
        contributors = [live[n - 1] for n in numbers]
        return Verdict(
            query=query,
            final_answer=draft.final_answer,
            reasoning=draft.reasoning,
            confidence=draft.confidence,
            rulings=_rulings(critiques, draft),
            contributing_agents=[a.agent_id for a in contributors],
            sources=list(dict.fromkeys(s for a in contributors for s in a.sources)),
        )


def _blocks(query, live, critiques, responses) -> list[tuple[str, str]]:
    number = {a.agent_id: i for i, a in enumerate(live, 1)}
    response = {r.critique_id: r for r in responses}
    entries = []
    for c in critiques:
        about = number.get(c.target_agent_id)
        entry = f"About answer {about}: {format_critique(c)}"
        reply = response.get(c.id)
        if reply and reply.decision is not ResponseDecision.NO_RESPONSE:
            entry += f"\n  Author's response: {reply.decision.value}. {reply.reason}"
        entries.append(entry)
    note = "Answers may have been revised since these critiques were written.\n\n"
    return [
        ("QUESTION", query),
        *((f"ANSWER {i}", format_answer(a)) for i, a in enumerate(live, 1)),
        ("CRITIQUES", note + "\n\n".join(entries) if entries else ""),
    ]


def _rulings(critiques: list[Critique], draft: VerdictDraft) -> list[Ruling]:
    given = {r.critique_id: r for r in reversed(draft.rulings)}
    return [
        Ruling(**given[c.id].model_dump())
        if c.id in given
        else _unresolved(c, "The judge did not rule on this critique.")
        for c in critiques
    ]


def _unresolved(critique: Critique, reason: str) -> Ruling:
    return Ruling(critique_id=critique.id, decision=RulingDecision.UNRESOLVED, reason=reason)


def _failed(query: str, critiques: list[Critique], error: str) -> Verdict:
    rulings = [_unresolved(c, "The judge failed.") for c in critiques]
    return Verdict(query=query, rulings=rulings, failed=True, error=error)
