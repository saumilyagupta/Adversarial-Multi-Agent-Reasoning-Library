"""Agent: prompt + provider + optional memory + optional RAG.

Two explicit operations:
- answer():   independent answer to a query        -> AgentAnswer
- critique(): structured critique of another answer -> Critique
"""

from typing import Optional

from amar.providers.base import LLMProvider
from amar.io.schemas import AgentAnswer, Critique, IssueType
from amar.io.parsing import parse_structured, ParseError
from amar.observability.logging import get_logger
from amar.core.memory import Memory, SharedMemory

logger = get_logger("agent")

_ANSWER_FORMAT = (
    'Respond ONLY with a JSON object: '
    '{"agent_id": "<id>", "raw_answer": "<answer>", '
    '"confidence": <0.0-1.0>, "reasoning": "<why>"}'
)
_CRITIQUE_FORMAT = (
    'Respond ONLY with a JSON object: '
    '{"critic_agent_id":"<id>","target_agent_id":"<id>",'
    '"issue_type":"logical|factual|completeness","description":"<issue>",'
    '"severity":"low|medium|high|critical","suggested_fix":"<fix or null>"}'
)


class Agent:
    _counter = 0  # TODO(Phase 1): not thread-safe; use threading.Lock or uuid4 when agents run concurrently

    def __init__(
        self,
        prompt: str,
        provider: LLMProvider,
        *,
        memory: bool = False,
        shared_memory: Optional[SharedMemory] = None,
        rag_store=None,
        rag_k: int = 5,
        agenttype: str = "default",
        name: Optional[str] = None,
    ):
        Agent._counter += 1
        self.name = name or f"agent_{Agent._counter}"
        self.prompt = prompt
        self.agenttype = agenttype
        self.rag_k = rag_k
        self._provider = provider
        self._rag_store = rag_store
        self._shared_memory = shared_memory
        self._memory = Memory() if (memory and shared_memory is None) else None

    # ---- context helpers -------------------------------------------------

    def _memory_context(self) -> str:
        if self._shared_memory:
            return self._shared_memory.get_context_string()
        if self._memory:
            return self._memory.get_context_string()
        return ""

    def _rag_context(self, rag_query: str) -> tuple[str, list[str]]:
        """Retrieve RAG context ONCE. Returns (context_text, sources)."""
        if not self._rag_store:
            return "", []
        results = self._rag_store.search(rag_query, k=self.rag_k)
        if not results:
            return "", []
        parts = ["## Relevant Context from Documents:"]
        sources: list[str] = []
        for r in results:
            parts.append(f"\n---\n{r.content}")
            if r.source and r.source not in sources:
                sources.append(r.source)
        return "\n".join(parts), sources

    def _build_system(self, extra: str, fmt: str, rag_text: str) -> str:
        parts = [self.prompt]
        mem = self._memory_context()
        if mem:
            parts.append(mem)
        if rag_text:
            parts.append(rag_text)
        if extra:
            parts.append(extra)
        parts.append(f"\n## Response Format\n{fmt}")
        return "\n\n".join(parts)

    # ---- operations ------------------------------------------------------

    def answer(self, query: str, context: str = "", *, seed: Optional[int] = None) -> AgentAnswer:
        rag_text, sources = self._rag_context(query)   # single retrieval
        system = self._build_system(context, _ANSWER_FORMAT, rag_text)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ]
        completion = self._provider.complete(
            messages, response_format={"type": "json_object"}, seed=seed
        )
        try:
            result = parse_structured(completion.content, AgentAnswer)
        except ParseError:
            logger.warning("[%s] answer parse failed; using raw text", self.name)
            result = AgentAnswer(agent_id=self.name, raw_answer=completion.content, confidence=0.0, failed=True)
        result = result.model_copy(update={"agent_id": self.name, "sources": sources})
        if self._shared_memory is not None:
            self._shared_memory.add(query, result.raw_answer, agent_id=self.name)
        elif self._memory is not None:
            self._memory.add(query, result.raw_answer)
        return result

    def critique(
        self,
        target: AgentAnswer,
        rules: str,
        *,
        topic: str = "",
        seed: Optional[int] = None,
    ) -> Critique:
        # RAG query is the TOPIC, not the critique blob (fixes irrelevant retrieval)
        rag_text, _ = self._rag_context(topic or target.raw_answer)
        user = (
            f"{rules}\n\n## Answer to critique (from {target.agent_id})\n"
            f"{target.raw_answer}\n\nConfidence: {target.confidence:.0%}"
        )
        system = self._build_system("", _CRITIQUE_FORMAT, rag_text)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        completion = self._provider.complete(
            messages, response_format={"type": "json_object"}, seed=seed
        )
        try:
            result = parse_structured(completion.content, Critique)
        except ParseError:
            logger.warning("[%s] critique parse failed; using fallback", self.name)
            result = Critique(
                critic_agent_id=self.name,
                target_agent_id=target.agent_id,
                issue_type=IssueType.COMPLETENESS,
                description=completion.content,
            )
        return result.model_copy(
            update={"critic_agent_id": self.name, "target_agent_id": target.agent_id}
        )

    @property
    def has_rag(self) -> bool:
        return self._rag_store is not None

    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', type='{self.agenttype}', rag={self.has_rag})"
