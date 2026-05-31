# amar/io/parsing.py
"""Single robust parser: raw model text -> validated Pydantic schema."""

import re
from typing import Iterator
from pydantic import BaseModel, ValidationError


class ParseError(ValueError):
    """Raised when model output cannot be parsed into the target schema."""


def _json_candidates(content: str) -> Iterator[str]:
    """Yield progressively looser JSON candidate substrings."""
    text = content.strip()
    yield text
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        yield fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        yield brace.group(0)


def parse_structured(content: str, schema: type[BaseModel]) -> BaseModel:
    """Parse model output into a validated schema instance.

    Tries strict JSON, then a fenced ```json block, then the first
    embedded {...} object. Raises ParseError if none validate.
    """
    last_err: Exception | None = None
    for candidate in _json_candidates(content):
        try:
            return schema.model_validate_json(candidate)
        except (ValidationError, ValueError) as e:
            last_err = e
            continue
    raise ParseError(
        f"Could not parse {schema.__name__} from output: {last_err}"
    )
