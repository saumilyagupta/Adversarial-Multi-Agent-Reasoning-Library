"""Agent: a role prompt and a provider, with optional memory and retrieval.

- answer():   answer a question                  -> AgentAnswer
- critique(): review someone else's answer       -> CritiqueReport
- revise():   respond to critiques of an answer  -> Revision
"""

import itertools
import re
from typing import Iterable, Optional

from amar.core.calls import CallLog, ask
from amar.core.memory import Memory, SharedMemory
from amar.core.prompts import (
    ANSWER_FORMAT,
    COMPLETENESS_CRITIC,
    CRITIQUE_FORMAT,
    DEFAULT_RULES,
    FACTUAL_CRITIC,
    LOGICAL_CRITIC,
    REVISION_FORMAT,
    build_messages,
)
from amar.io.parsing import ParseError
from amar.io.schemas import (
    AgentAnswer,
    AnswerDraft,
    Critique,
    CritiqueDraft,
    CritiqueReport,
    CritiqueResponse,
    ResponseDecision,
    Revision,
    RevisionDraft,
)
from amar.providers.base import LLMProvider

_QUOTE_MARKS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTE_MARKS)).strip().casefold()


def _quote_is_in(quote: Optional[str], answer_text: str) -> Optional[bool]:
    """None if there is no quote. Otherwise, whether every part of it (parts
    are separated by an ellipsis) appears in the answer."""
    parts = [_normalise(p).strip(" \"'") for p in re.split(r"\.{3}|\u2026", quote or "")]
    parts = [p for p in parts if p]
    if not parts:
        return None
    haystack = _normalise(answer_text)
    return all(p in haystack for p in parts)


def format_answer(answer: AgentAnswer) -> str:
    """The parts of an answer that reviewers see. Omits the author and their confidence."""
    parts = [answer.raw_answer]
    if answer.reasoning:
        parts.append(f"Reasoning: {answer.reasoning}")
    if answer.assumptions:
        parts.append("Assumptions:\n" + "\n".join(f"- {a}" for a in answer.assumptions))
    return "\n\n".join(parts)


def format_critique(c: Critique) -> str:
    """One critique, without the critic's name."""
    lines = [f"{c.id} [{c.issue_type.value}, {c.severity.value}] {c.description}"]
    if c.quote and c.quote_verified is not None:
        note = "" if c.quote_verified else " (NOT FOUND in the answer)"
        lines.append(f'  Quote{note}: "{c.quote}"')
    if c.suggested_fix:
        lines.append(f"  Suggested fix: {c.suggested_fix}")
    return "\n".join(lines)


class Agent:
    _ids = itertools.count(1)

    def __init__(
        self,
        prompt: str,
        provider: LLMProvider,
        *,
        memory: bool = False,
        shared_memory: Optional[SharedMemory] = None,
        rag_store=None,
        rag_k: int = 5,
        name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.name = name or f"agent_{next(Agent._ids)}"
        self.prompt = prompt
        self.rag_k = rag_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._provider = provider
        self._rag_store = rag_store
        self._shared_memory = shared_memory
        self._memory = Memory() if (memory and shared_memory is None) else None

    # ---- memory and retrieval ------------------------------------------------

    def memory_context(self) -> str:
        """Earlier conversation, as text."""
        store = self._memory if self._shared_memory is None else self._shared_memory
        return "" if store is None else store.get_context_string()

    def remember(self, query: str, answer: AgentAnswer) -> None:
        """Store an exchange. Failed answers are never stored."""
        if answer.failed:
            return
        if self._shared_memory is not None:
            self._shared_memory.add(query, answer.raw_answer, agent_id=self.name)
        elif self._memory is not None:
            self._memory.add(query, answer.raw_answer)

    def _retrieve(self, query: str) -> tuple[str, list[str]]:
        """Return (passages, sources) for a query."""
        if self._rag_store is None:
            return "", []
        results = self._rag_store.search(query, k=self.rag_k)
        passages = "\n---\n".join(r.content for r in results)
        return passages, list(dict.fromkeys(r.source for r in results if r.source))

    def _ask(self, messages, schema, phase, seed, log):
        options = {"temperature": self.temperature, "max_tokens": self.max_tokens, "seed": seed}
        return ask(
            log or CallLog(),
            self._provider,
            messages,
            schema,
            agent=self.name,
            phase=phase,
            options=options,
        )

    # ---- operations ----------------------------------------------------------

    def answer(
        self,
        query: str,
        context: str = "",
        *,
        seed: Optional[int] = None,
        log: Optional[CallLog] = None,
        memory_context: Optional[str] = None,
        remember: bool = True,
    ) -> AgentAnswer:
        """Answer a question. Raises ProviderError if the call fails.

        `memory_context` replaces the agent's own memory for this call.
        """
        passages, sources = self._retrieve(query)
        history = self.memory_context() if memory_context is None else memory_context
        messages = build_messages(
            self.prompt,
            "Answer the question.",
            ANSWER_FORMAT,
            [
                ("EARLIER CONVERSATION", history),
                ("RETRIEVED DOCUMENTS", passages),
                ("CONTEXT", context),
                ("QUESTION", query),
            ],
        )
        try:
            draft = self._ask(messages, AnswerDraft, "answer", seed, log)
        except ParseError as e:
            return AgentAnswer(
                agent_id=self.name, raw_answer=e.content, confidence=0.0, failed=True
            )
        result = AgentAnswer(agent_id=self.name, sources=sources, **draft.model_dump())
        if remember:
            self.remember(query, result)
        return result

    def critique(
        self,
        question: str,
        target: AgentAnswer,
        rules: str = DEFAULT_RULES,
        *,
        seed: Optional[int] = None,
        log: Optional[CallLog] = None,
    ) -> CritiqueReport:
        """Review an answer. Raises ProviderError if the call fails.

        The critic is not told who wrote the answer or how confident they were,
        and its memory is not used, because it may contain other agents' answers.
        """
        report = CritiqueReport(critic_agent_id=self.name, target_agent_id=target.agent_id)
        passages, _ = self._retrieve(question)
        answer_text = format_answer(target)
        messages = build_messages(
            self.prompt,
            rules,
            CRITIQUE_FORMAT,
            [
                ("RETRIEVED DOCUMENTS", passages),
                ("QUESTION", question),
                ("ANSWER TO REVIEW", answer_text),
            ],
        )
        try:
            draft = self._ask(messages, CritiqueDraft, "critique", seed, log)
        except ParseError as e:
            return report.model_copy(update={"failed": True, "error": str(e)})
        critiques = [
            Critique(
                id=f"C{i}",
                critic_agent_id=self.name,
                target_agent_id=target.agent_id,
                quote_verified=_quote_is_in(issue.quote, answer_text),
                **issue.model_dump(),
            )
            for i, issue in enumerate(draft.issues, 1)
        ]
        return report.model_copy(update={"critiques": critiques})

    def revise(
        self,
        question: str,
        own_answer: AgentAnswer,
        critiques: Iterable[Critique],
        *,
        seed: Optional[int] = None,
        log: Optional[CallLog] = None,
    ) -> Revision:
        """Accept or rebut each critique. Raises ProviderError if the call fails.

        The answer changes only if at least one critique is accepted, so an
        agent cannot drift to another view without naming a reason.
        """
        critiques = list(critiques)
        unchanged = Revision(agent_id=self.name, answer=own_answer)
        if not critiques:
            return unchanged
        passages, _ = self._retrieve(question)
        messages = build_messages(
            self.prompt,
            "You answered a question and reviewers critiqued your answer. Respond to them.",
            REVISION_FORMAT,
            [
                ("RETRIEVED DOCUMENTS", passages),
                ("QUESTION", question),
                ("YOUR ANSWER", format_answer(own_answer)),
                ("CRITIQUES", "\n\n".join(format_critique(c) for c in critiques)),
            ],
        )
        try:
            draft = self._ask(messages, RevisionDraft, "revise", seed, log)
        except ParseError as e:
            return unchanged.model_copy(update={"failed": True, "error": str(e)})

        given = {r.critique_id: r for r in reversed(draft.responses)}
        responses = [
            CritiqueResponse(critique_id=c.id, **given[c.id].model_dump(exclude={"critique_id"}))
            if c.id in given
            else CritiqueResponse(critique_id=c.id, decision=ResponseDecision.NO_RESPONSE)
            for c in critiques
        ]
        accepted = any(r.decision is ResponseDecision.ACCEPT for r in responses)
        if not accepted or draft.revised_answer is None:
            return unchanged.model_copy(update={"responses": responses})
        answer = own_answer.model_copy(update=draft.revised_answer.model_dump())
        return Revision(
            agent_id=self.name, answer=answer, changed=answer != own_answer, responses=responses
        )

    @property
    def model(self) -> Optional[str]:
        return getattr(self._provider, "model", None)

    @property
    def has_rag(self) -> bool:
        return self._rag_store is not None

    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', rag={self.has_rag})"


def critic_panel(provider: LLMProvider, **agent_options) -> list[Agent]:
    """Three specialist critics: logic, facts and completeness."""
    prompts = {
        "logical_critic": LOGICAL_CRITIC,
        "factual_critic": FACTUAL_CRITIC,
        "completeness_critic": COMPLETENESS_CRITIC,
    }
    return [Agent(p, provider, name=name, **agent_options) for name, p in prompts.items()]


def require_unique_names(names: Iterable[str]) -> None:
    """Results are looked up by name, so names must not repeat."""
    names = list(names)
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"Agent names must be unique; repeated: {', '.join(repeated)}")
