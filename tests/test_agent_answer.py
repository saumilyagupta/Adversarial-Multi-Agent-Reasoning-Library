# tests/test_agent_answer.py
from amar.core.agent import Agent
from amar.io.schemas import AgentAnswer


def test_obedient_json_populates_answer(fake_provider_factory):
    # The exact case the OLD code dropped: model obeys the JSON spec.
    provider = fake_provider_factory([
        '{"agent_id":"a1","raw_answer":"Use microservices","confidence":0.82,'
        '"reasoning":"scales better"}'
    ])
    agent = Agent(prompt="You are an architect.", provider=provider, name="a1")

    result = agent.answer("Should we migrate?")

    assert isinstance(result, AgentAnswer)
    assert result.raw_answer == "Use microservices"   # OLD code returned ""
    assert result.confidence == 0.82                    # OLD code returned 0.5


def test_answer_retrieves_rag_once(fake_provider_factory, fake_rag_factory):
    from amar.RAG.faiss_store import SearchResult
    store = fake_rag_factory([
        SearchResult(content="doc text", source="r.pdf", score=0.9, metadata={})
    ])
    provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok"}'])
    agent = Agent(prompt="p", provider=provider, name="a", rag_store=store, rag_k=3)

    result = agent.answer("query")

    assert store.search_count == 1                      # OLD code searched twice
    assert result.sources == ["r.pdf"]


def test_answer_requests_json_response_format(fake_provider_factory):
    provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok"}'])
    agent = Agent(prompt="p", provider=provider, name="a")
    agent.answer("q", seed=7)
    call = provider.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["seed"] == 7


def test_answer_parse_failure_fallback(fake_provider_factory):
    # Non-JSON model output -> fallback AgentAnswer carrying raw text, confidence 0.0
    provider = fake_provider_factory(["totally not json"])
    agent = Agent(prompt="p", provider=provider, name="a")

    result = agent.answer("q")

    assert result.raw_answer == "totally not json"
    assert result.confidence == 0.0
    assert result.agent_id == "a"
