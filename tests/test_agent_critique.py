# tests/test_agent_critique.py
from amar.core.agent import Agent
from amar.io.schemas import AgentAnswer, Critique, IssueType


def _target():
    return AgentAnswer(agent_id="other", raw_answer="The sky is green.", confidence=0.6)


def test_critique_returns_validated_critique(fake_provider_factory):
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"factual","description":"Sky is blue.","severity":"high"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c")

    result = agent.critique(_target(), rules="Check facts.")

    assert isinstance(result, Critique)
    assert result.issue_type == IssueType.FACTUAL
    assert result.severity.value == "high"
    assert result.critic_agent_id == "c"
    assert result.target_agent_id == "other"


def test_critique_rag_query_uses_topic_not_blob(fake_provider_factory, fake_rag_factory):
    from amar.RAG.faiss_store import SearchResult
    store = fake_rag_factory([SearchResult(content="x", source="s", score=0.5, metadata={})])
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"logical","description":"d"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c", rag_store=store)

    agent.critique(_target(), rules="Critique this.", topic="climate policy")

    assert store.search_count == 1
    assert store.last_query == "climate policy"      # NOT the critique prompt blob


def test_critique_only_sends_critique_schema(fake_provider_factory):
    provider = fake_provider_factory([
        '{"critic_agent_id":"c","target_agent_id":"other",'
        '"issue_type":"logical","description":"d"}'
    ])
    agent = Agent(prompt="critic", provider=provider, name="c")
    agent.critique(_target(), rules="r")
    system = provider.calls[0]["messages"][0]["content"]
    # critique format present, answer format ("raw_answer") absent
    assert "critic_agent_id" in system
    assert "raw_answer" not in system
