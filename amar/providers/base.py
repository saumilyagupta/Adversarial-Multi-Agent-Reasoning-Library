"""LLM provider seam. Providers return RAW model text; they do not
parse domain JSON. Parsing lives in amar.io.parsing."""

from dataclasses import dataclass, field
from typing import Optional, Protocol


class ProviderError(Exception):
    """Raised when an LLM provider call fails."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage = field(default_factory=Usage)


class LLMProvider(Protocol):
    """Implementations must be safe to call from several threads, and must raise
    ProviderError for any failed call. `None` options mean "use the backend default"."""

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion: ...
