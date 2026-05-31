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
