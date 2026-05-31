# tests/test_schemas.py
from amar.io.schemas import AgentAnswer, Critique, IssueType, CritiqueSeverity


def test_agent_answer_defaults():
    a = AgentAnswer(agent_id="x", raw_answer="hello")
    assert a.confidence == 0.5
    assert a.sources == []
    assert a.reasoning == ""


def test_agent_answer_confidence_bounds():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        AgentAnswer(agent_id="x", raw_answer="y", confidence=1.5)


def test_critique_roundtrip_from_json():
    c = Critique.model_validate_json(
        '{"critic_agent_id":"a","target_agent_id":"b",'
        '"issue_type":"logical","description":"bad logic"}'
    )
    assert c.issue_type == IssueType.LOGICAL
    assert c.severity == CritiqueSeverity.MEDIUM
