# tests/test_parsing.py
import pytest

from amar.io.parsing import ParseError, parse_structured
from amar.io.schemas import AgentAnswer


def test_parse_strict_json():
    out = parse_structured(
        '{"agent_id":"a","raw_answer":"hi","confidence":0.8}', AgentAnswer
    )
    assert out.raw_answer == "hi"
    assert out.confidence == 0.8


def test_parse_json_embedded_in_prose():
    content = 'Sure! Here is my answer:\n{"agent_id":"a","raw_answer":"hi"}\nDone.'
    out = parse_structured(content, AgentAnswer)
    assert out.raw_answer == "hi"


def test_parse_fenced_code_block():
    content = '```json\n{"agent_id":"a","raw_answer":"hi"}\n```'
    out = parse_structured(content, AgentAnswer)
    assert out.raw_answer == "hi"


def test_parse_unparseable_raises():
    with pytest.raises(ParseError):
        parse_structured("no json here at all", AgentAnswer)
