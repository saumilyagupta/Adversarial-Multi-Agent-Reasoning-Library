"""Every model call goes through a CallLog, which records it and enforces the budget."""

import threading
import time
from dataclasses import dataclass
from typing import Optional, TypeVar

from pydantic import BaseModel

from amar.io.parsing import ParseError, parse_structured
from amar.observability.logging import get_logger
from amar.providers.base import LLMProvider, ProviderError, Usage

logger = get_logger("calls")

T = TypeVar("T", bound=BaseModel)

PARSE_ATTEMPTS = 2
CHARS_PER_TOKEN_ESTIMATE = 4
# Held back from the debate so that the judge can still decide.
JUDGE_TOKEN_SHARE = 0.2
JUDGE_CALLS = 1


class BudgetExceeded(ProviderError):
    """Raised instead of making a call that the budget no longer allows."""


@dataclass(frozen=True)
class Budget:
    """Limits for one run.

    `max_calls` is exact. `max_tokens` is checked before each call, so calls
    already in flight can take the total past it.
    """

    max_tokens: Optional[int] = None
    max_calls: Optional[int] = None

    def __post_init__(self):
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.max_calls is not None and self.max_calls <= JUDGE_CALLS:
            raise ValueError(f"max_calls must be more than {JUDGE_CALLS}, which the judge needs")


class CallRecord(BaseModel):
    index: int
    phase: str
    agent: str
    model: Optional[str] = None
    messages: list[dict]
    options: dict
    output: Optional[str] = None
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    latency_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _estimate_usage(messages: list[dict], output: str) -> Usage:
    prompt_chars = sum(len(m["content"]) for m in messages)
    return Usage(
        prompt_chars // CHARS_PER_TOKEN_ESTIMATE + 1, len(output) // CHARS_PER_TOKEN_ESTIMATE + 1
    )


class CallLog:
    """Thread-safe record of the model calls in one run."""

    def __init__(self, budget: Optional[Budget] = None):
        self.budget = budget or Budget()
        self.budget_exhausted = False
        self._lock = threading.Lock()
        self._started = 0
        self._tokens = 0
        self._records: list[CallRecord] = []

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return sorted(self._records, key=lambda r: r.index)

    def _reserve(self, final: bool) -> int:
        max_calls, max_tokens = self.budget.max_calls, self.budget.max_tokens
        if not final:
            max_calls = None if max_calls is None else max_calls - JUDGE_CALLS
            max_tokens = None if max_tokens is None else max_tokens * (1 - JUDGE_TOKEN_SHARE)
        with self._lock:
            if max_calls is not None and self._started >= max_calls:
                self.budget_exhausted = True
                raise BudgetExceeded(f"call budget reached ({self._started} calls)")
            if max_tokens is not None and self._tokens >= max_tokens:
                self.budget_exhausted = True
                raise BudgetExceeded(f"token budget reached ({self._tokens} tokens)")
            self._started += 1
            return self._started

    def complete(
        self,
        provider: LLMProvider,
        messages: list[dict],
        *,
        agent: str,
        phase: str,
        options: Optional[dict] = None,
        final: bool = False,
    ) -> str:
        """Make one call. `final` marks judge calls, which may use the reserve."""
        options = {k: v for k, v in (options or {}).items() if v is not None}
        record = CallRecord(
            index=self._reserve(final),
            phase=phase,
            agent=agent,
            model=getattr(provider, "model", None),
            messages=messages,
            options=options,
        )
        start = time.perf_counter()
        try:
            completion = provider.complete(messages, **options)
        except ProviderError as e:
            self._add(record, latency_s=time.perf_counter() - start, error=str(e))
            raise
        usage = completion.usage
        estimated = usage.total_tokens == 0
        if estimated:
            usage = _estimate_usage(messages, completion.content)
        self._add(
            record,
            latency_s=time.perf_counter() - start,
            output=completion.content,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            tokens_estimated=estimated,
        )
        return completion.content

    def _add(self, record: CallRecord, **result) -> None:
        done = record.model_copy(update=result)
        with self._lock:
            self._records.append(done)
            self._tokens += done.total_tokens


def ask(
    log: CallLog,
    provider: LLMProvider,
    messages: list[dict],
    schema: type[T],
    *,
    agent: str,
    phase: str,
    options: Optional[dict] = None,
    final: bool = False,
) -> T:
    """Call the model and parse its reply. An invalid reply is sent back once
    with the error. Raises ParseError if the second reply is also invalid."""
    options = {**(options or {}), "response_format": {"type": "json_object"}}
    for attempt in range(1, PARSE_ATTEMPTS + 1):
        content = log.complete(
            provider, messages, agent=agent, phase=phase, options=options, final=final
        )
        try:
            return parse_structured(content, schema)
        except ParseError as e:
            logger.warning("[%s] %s reply %d invalid: %s", agent, phase, attempt, e)
            if attempt == PARSE_ATTEMPTS:
                raise
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"That reply was not valid. {e}\n"
                    "Reply again with only the JSON object described above.",
                },
            ]
    raise AssertionError("unreachable")
