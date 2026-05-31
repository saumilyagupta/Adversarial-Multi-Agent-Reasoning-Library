# amar/providers/openai_provider.py
"""OpenAI-compatible provider (works with vLLM, local servers, etc.)."""

from typing import Optional
from openai import OpenAI

from .base import Completion, Usage, ProviderError


class OpenAIProvider:
    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: str = "EMPTY",
    ):
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion:
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                seed=seed,
                response_format=response_format,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001 — re-raised as typed error
            raise ProviderError(f"LLM call failed: {e}") from e

        msg = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        usage = Usage(u.prompt_tokens, u.completion_tokens) if u else Usage()
        return Completion(content=msg, usage=usage)
