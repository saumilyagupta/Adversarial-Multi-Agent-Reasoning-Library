"""OpenAI-compatible provider (works with vLLM, local servers, etc.)."""

from typing import Optional

from openai import OpenAI

from .base import Completion, ProviderError, Usage

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_RETRIES = 2


class OpenAIProvider:
    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: str = "EMPTY",
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.model = model
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        max_tokens: Optional[int] = None,
    ) -> Completion:
        # Only include optional params when set. Strict OpenAI-compatible
        # backends (e.g. Gemini) reject unknown/null fields like seed=null.
        options = {
            "temperature": temperature,
            "seed": seed,
            "response_format": response_format,
            "max_tokens": max_tokens,
        }
        params = {k: v for k, v in options.items() if v is not None}

        try:
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, **params
            )
        except Exception as e:  # noqa: BLE001 - re-raised as typed error
            raise ProviderError(f"LLM call failed: {e}") from e

        if not resp.choices:
            raise ProviderError("LLM returned a response with no choices")
        u = getattr(resp, "usage", None)
        usage = Usage(u.prompt_tokens or 0, u.completion_tokens or 0) if u else Usage()
        return Completion(content=resp.choices[0].message.content or "", usage=usage)
