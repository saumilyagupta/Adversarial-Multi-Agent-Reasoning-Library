# tests/test_inference.py
from amar.core.agent import Agent
from amar.core.inference import infer, InferenceResults


def test_infer_collects_answers(fake_provider_factory):
    a = Agent(prompt="p", provider=fake_provider_factory(
        ['{"agent_id":"a","raw_answer":"AA","confidence":0.7}']), name="a")
    b = Agent(prompt="p", provider=fake_provider_factory(
        ['{"agent_id":"b","raw_answer":"BB","confidence":0.6}']), name="b")

    results = infer([a, b], "Q")

    assert isinstance(results, InferenceResults)
    assert results["a"].raw_answer == "AA"
    assert results["b"].confidence == 0.6


def test_infer_records_typed_failure_not_ghost(fake_provider_factory):
    from amar.providers.base import ProviderError

    class BoomProvider:
        def complete(self, *a, **k):
            raise ProviderError("down")

    a = Agent(prompt="p", provider=BoomProvider(), name="a")
    results = infer([a], "Q")

    assert results["a"].failed is True          # explicit, not confidence=0.0 ghost
    assert results["a"].confidence == 0.0


def test_argument_phase_collects_critiques(fake_provider_factory):
    from amar.core.argument import run_argument
    from amar.core.inference import InferenceResults
    from amar.io.schemas import AgentAnswer

    prior = InferenceResults(query="Q", results=[
        AgentAnswer(agent_id="a", raw_answer="AA", confidence=0.7),
        AgentAnswer(agent_id="b", raw_answer="BB", confidence=0.6),
    ])
    from amar.core.agent import Agent
    a = Agent(prompt="p", provider=fake_provider_factory([
        '{"critic_agent_id":"a","target_agent_id":"b","issue_type":"logical","description":"d1"}'
    ]), name="a")
    b = Agent(prompt="p", provider=fake_provider_factory([
        '{"critic_agent_id":"b","target_agent_id":"a","issue_type":"factual","description":"d2"}'
    ]), name="b")

    critiques = run_argument([a, b], prior, rules="Critique.")

    assert len(critiques) == 2           # each critiques the other once
    pairs = {(c.critic_agent_id, c.target_agent_id) for c in critiques}
    assert pairs == {("a", "b"), ("b", "a")}
