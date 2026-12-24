# tests/test_agent_memory_bug.py
from amar.core.agent import Agent
from amar.core.memory import SharedMemory


def test_first_answer_is_stored_in_private_memory(fake_provider_factory):
    provider = fake_provider_factory([
        '{"agent_id":"a","raw_answer":"first answer","confidence":0.7}'
    ])
    agent = Agent(prompt="p", provider=provider, name="a", memory=True)

    agent.answer("Q1")  # first call — must be stored even though memory started empty

    assert len(agent._memory) == 1
    assert agent._memory.get_history()[0].response == "first answer"


def test_first_answer_is_stored_in_shared_memory(fake_provider_factory):
    shared = SharedMemory()
    provider = fake_provider_factory([
        '{"agent_id":"a","raw_answer":"shared first","confidence":0.7}'
    ])
    agent = Agent(prompt="p", provider=provider, name="a", shared_memory=shared)

    agent.answer("Q1")

    assert len(shared) == 1
    assert shared.get_history()[0].response == "shared first"
