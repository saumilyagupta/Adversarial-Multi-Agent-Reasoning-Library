# tests/test_determinism.py
from amar.core.agent import Agent
from amar.core.inference import infer


def _make(fp):
    return Agent(prompt="p", provider=fp(
        ['{"agent_id":"a","raw_answer":"deterministic","confidence":0.9}']), name="a")


def test_same_seed_same_result(fake_provider_factory):
    r1 = infer([_make(fake_provider_factory)], "Q", seed=123)
    r2 = infer([_make(fake_provider_factory)], "Q", seed=123)
    assert r1["a"].raw_answer == r2["a"].raw_answer
    assert r1["a"].confidence == r2["a"].confidence


def test_seed_forwarded_to_provider(fake_provider_factory):
    fp = fake_provider_factory(['{"agent_id":"a","raw_answer":"x"}'])
    agent = Agent(prompt="p", provider=fp, name="a")
    infer([agent], "Q", seed=999)
    assert fp.calls[0]["seed"] == 999
