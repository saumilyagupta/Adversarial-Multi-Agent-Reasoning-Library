# amar/providers/base.py
"""LLM provider seam. Providers return RAW model text; they do not
parse domain JSON. Parsing lives in amar.io.parsing."""

from typing import Protocol, Optional
from dataclasses import dataclass, field


class ProviderError(Exception):
    """Raised when an LLM provider call fails."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage = field(default_factory=Usage)


class LLMProvider(Protocol):
    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion: ...
