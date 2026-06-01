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
        # Only include optional params when set. Strict OpenAI-compatible
        # backends (e.g. Gemini) reject unknown/null fields like seed=null.
        params: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if seed is not None:
            params["seed"] = seed
        if response_format is not None:
            params["response_format"] = response_format
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        try:
            resp = self._client.chat.completions.create(**params)
        except Exception as e:  # noqa: BLE001 — re-raised as typed error
            raise ProviderError(f"LLM call failed: {e}") from e

        msg = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        usage = Usage(u.prompt_tokens, u.completion_tokens) if u else Usage()
        return Completion(content=msg, usage=usage)
