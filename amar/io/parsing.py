"""Single robust parser: raw model text -> validated Pydantic schema."""

import json
from typing import Iterator, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class ParseError(ValueError):
    """Raised when model output cannot be parsed into the target schema.

    `content` holds the raw model text.
    """

    def __init__(self, message: str, content: str = ""):
        super().__init__(message)
        self.content = content


def _json_objects(text: str) -> Iterator[dict]:
    """Yield each outermost JSON object in the text, skipping other braces."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except (ValueError, RecursionError):
            end = pos + 1
        else:
            yield obj
        pos = text.find("{", end)


def parse_structured(content: str, schema: type[T]) -> T:
    """Return the first JSON object in the text that validates against the schema.

    The object may be bare, inside a code fence, or surrounded by prose.
    Raises ParseError if there is none.
    """
    problem = "no JSON object found"
    for obj in _json_objects(content):
        try:
            return schema.model_validate(obj)
        except ValidationError as e:
            problem = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'object'}: {err['msg']}" for err in e.errors()
            )
    raise ParseError(f"Could not parse {schema.__name__}: {problem}", content)
