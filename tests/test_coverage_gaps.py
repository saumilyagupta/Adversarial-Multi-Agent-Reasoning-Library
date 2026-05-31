# tests/test_coverage_gaps.py
"""Focused tests to cover uncovered branches in agent.py and inference.py."""

import pytest
from amar.core.agent import Agent
from amar.core.inference import InferenceResults, infer
from amar.core.memory import Memory, SharedMemory
from amar.io.schemas import AgentAnswer, IssueType


# ---------------------------------------------------------------------------
# Agent: memory injection (lines 60, 62, 84, 113)
#
# agent.py uses `is not None` checks for both _memory and _shared_memory, so
# memory is written on every call regardless of whether history is empty.
# The tests below pre-populate memory before calling answer() to exercise the
# context-injection paths (history present → injected into system prompt) as
# well as the entry-append paths.
# ---------------------------------------------------------------------------

class TestAgentMemoryInjection:
    """Test that agent with memory=True injects history into prompts (when non-empty)."""

    def test_memory_object_created_when_memory_true(self, fake_provider_factory):
        """Agent with memory=True should have a private Memory instance."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.9}',
        ])
        agent = Agent(prompt="p", provider=provider, memory=True, name="a")
        assert agent._memory is not None
        assert isinstance(agent._memory, Memory)

    def test_memory_context_injected_when_prepopulated(self, fake_provider_factory):
        """When memory already has entries, context is injected into the system prompt."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"New answer","confidence":0.9}',
        ])
        agent = Agent(prompt="You are helpful.", provider=provider, memory=True, name="a")
        # Pre-populate memory directly to exercise the context-injection path
        agent._memory.add("Previous question", "Previous answer")

        agent.answer("New question")

        system = provider.calls[0]["messages"][0]["content"]
        assert "Previous question" in system
        assert "Previous answer" in system
        assert "Previous Conversation" in system

    def test_memory_add_called_when_memory_is_truthy(self, fake_provider_factory):
        """When memory is non-empty (truthy), answer() appends a new entry."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"New answer","confidence":0.9}',
        ])
        agent = Agent(prompt="p", provider=provider, memory=True, name="a")
        # Pre-populate memory to exercise the entry-append path
        agent._memory.add("Old Q", "Old A")
        assert len(agent._memory) == 1

        agent.answer("New question")

        assert len(agent._memory) == 2
        assert agent._memory.get_history()[-1].query == "New question"
        assert agent._memory.get_history()[-1].response == "New answer"

    def test_no_memory_when_memory_false(self, fake_provider_factory):
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.8}',
        ])
        agent = Agent(prompt="p", provider=provider, memory=False, name="a")
        assert agent._memory is None

    def test_memory_not_created_when_shared_memory_provided(self, fake_provider_factory):
        """When shared_memory is given, private memory should be None."""
        shared = SharedMemory()
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.8}',
        ])
        agent = Agent(prompt="p", provider=provider, shared_memory=shared, name="a")
        assert agent._memory is None
        assert agent._shared_memory is shared

    def test_no_memory_context_when_memory_empty(self, fake_provider_factory):
        """Empty memory (no history) produces no context injection in the system prompt."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.8}',
        ])
        agent = Agent(prompt="p", provider=provider, memory=True, name="a")
        agent.answer("Q")
        system = provider.calls[0]["messages"][0]["content"]
        assert "Previous Conversation" not in system


# ---------------------------------------------------------------------------
# Agent: shared_memory injection (lines 60, 111)
#
# Tests below pre-populate shared memory before calling answer() to exercise
# the context-injection paths (history present → injected into system prompt)
# and the entry-append paths.
# ---------------------------------------------------------------------------

class TestAgentSharedMemory:
    def test_shared_memory_object_assigned(self, fake_provider_factory):
        """Agent with shared_memory has it assigned."""
        shared = SharedMemory()
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.85}',
        ])
        agent = Agent(prompt="p", provider=provider, shared_memory=shared, name="a")
        assert agent._shared_memory is shared

    def test_shared_memory_context_injected_when_prepopulated(self, fake_provider_factory):
        """When shared memory has entries, context appears in the system prompt."""
        shared = SharedMemory()
        # Pre-populate shared memory to exercise the context-injection path
        shared.add("Prior question", "Prior response", agent_id="other_agent")

        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Response","confidence":0.8}',
        ])
        agent = Agent(prompt="p", provider=provider, shared_memory=shared, name="a")
        agent.answer("My question")

        system = provider.calls[0]["messages"][0]["content"]
        assert "Prior question" in system
        assert "Prior response" in system
        assert "Shared Conversation History" in system

    def test_shared_memory_add_called_when_truthy(self, fake_provider_factory):
        """When shared memory is non-empty (truthy), answer() appends to it."""
        shared = SharedMemory()
        # Pre-populate shared memory to exercise the entry-append path
        shared.add("Seed Q", "Seed A", agent_id="seeder")
        assert len(shared) == 1

        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"My response","confidence":0.8}',
        ])
        agent = Agent(prompt="p", provider=provider, shared_memory=shared, name="a")
        agent.answer("My question")

        assert len(shared) == 2
        last = shared.get_history()[-1]
        assert last.query == "My question"
        assert last.response == "My response"
        assert last.metadata["agent_id"] == "a"

    def test_two_agents_with_prepopulated_shared_memory(self, fake_provider_factory):
        """Two agents using the same shared_memory pool see each other's pre-seeded context."""
        shared = SharedMemory()
        # Seed with one entry to exercise the context-injection path
        shared.add("Seed", "Seed resp", agent_id="seed")

        provider_a = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"R_A","confidence":0.8}',
        ])
        provider_b = fake_provider_factory([
            '{"agent_id":"b","raw_answer":"R_B","confidence":0.9}',
        ])
        agent_a = Agent(prompt="p", provider=provider_a, shared_memory=shared, name="a")
        agent_b = Agent(prompt="p", provider=provider_b, shared_memory=shared, name="b")

        agent_a.answer("Q_A")
        agent_b.answer("Q_B")

        # Both agents should have appended to shared memory
        assert len(shared) == 3  # 1 seed + 2 from agents
        assert len(shared.get_by_agent("a")) == 1
        assert len(shared.get_by_agent("b")) == 1


# ---------------------------------------------------------------------------
# Agent: extra context parameter in answer() (line 88 - _build_system extra branch)
# ---------------------------------------------------------------------------

class TestAgentExtraContext:
    def test_extra_context_appended_to_system_prompt(self, fake_provider_factory):
        """Non-empty context= argument in answer() is added to the system prompt."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.8}',
        ])
        agent = Agent(prompt="Base prompt.", provider=provider, name="a")

        agent.answer("Q", context="This is additional context.")

        system = provider.calls[0]["messages"][0]["content"]
        assert "This is additional context." in system

    def test_empty_context_not_appended(self, fake_provider_factory):
        """Empty context= (default) does not add extra content to system prompt."""
        provider = fake_provider_factory([
            '{"agent_id":"a","raw_answer":"Answer","confidence":0.8}',
        ])
        agent = Agent(prompt="Base prompt.", provider=provider, name="a")

        agent.answer("Q")

        system = provider.calls[0]["messages"][0]["content"]
        # Only prompt and response format should be present
        assert "Base prompt." in system


# ---------------------------------------------------------------------------
# Agent: RAG empty results path (line 71)
# ---------------------------------------------------------------------------

class TestAgentRagEmptyResults:
    def test_rag_store_returns_empty_results(self, fake_provider_factory, fake_rag_factory):
        store = fake_rag_factory([])  # No results
        provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok","confidence":0.7}'])
        agent = Agent(prompt="p", provider=provider, name="a", rag_store=store)

        result = agent.answer("query with no rag results")

        assert result.raw_answer == "ok"
        assert result.sources == []
        assert store.search_count == 1

    def test_rag_empty_results_no_context_in_system(self, fake_provider_factory, fake_rag_factory):
        store = fake_rag_factory([])
        provider = fake_provider_factory(['{"agent_id":"a","raw_answer":"ok","confidence":0.7}'])
        agent = Agent(prompt="p", provider=provider, name="a", rag_store=store)

        agent.answer("query")

        system = provider.calls[0]["messages"][0]["content"]
        assert "Relevant Context from Documents" not in system


# ---------------------------------------------------------------------------
# Agent: critique ParseError fallback (lines 140-142)
# ---------------------------------------------------------------------------

class TestAgentCritiqueParseErrorFallback:
    def test_critique_fallback_on_bad_json(self, fake_provider_factory):
        from amar.io.schemas import Critique
        provider = fake_provider_factory(["this is not valid json at all"])
        agent = Agent(prompt="critic", provider=provider, name="c")
        target = AgentAnswer(agent_id="other", raw_answer="Some answer", confidence=0.6)

        result = agent.critique(target, rules="Be critical.")

        assert isinstance(result, Critique)
        assert result.critic_agent_id == "c"
        assert result.target_agent_id == "other"
        assert result.issue_type == IssueType.COMPLETENESS
        assert "this is not valid json at all" in result.description

    def test_critique_fallback_sets_correct_agent_ids(self, fake_provider_factory):
        provider = fake_provider_factory(["not json"])
        agent = Agent(prompt="critic", provider=provider, name="my_critic")
        target = AgentAnswer(agent_id="my_target", raw_answer="Answer", confidence=0.7)

        result = agent.critique(target, rules="r")

        assert result.critic_agent_id == "my_critic"
        assert result.target_agent_id == "my_target"


# ---------------------------------------------------------------------------
# Agent: has_rag property (line 154)
# ---------------------------------------------------------------------------

class TestAgentHasRag:
    def test_has_rag_false_when_no_rag_store(self, fake_provider_factory):
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="a")
        assert agent.has_rag is False

    def test_has_rag_true_when_rag_store_provided(self, fake_provider_factory, fake_rag_factory):
        store = fake_rag_factory()
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="a", rag_store=store)
        assert agent.has_rag is True


# ---------------------------------------------------------------------------
# Agent: __repr__ (line 157)
# ---------------------------------------------------------------------------

class TestAgentRepr:
    def test_repr_contains_name(self, fake_provider_factory):
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="my_agent")
        r = repr(agent)
        assert "my_agent" in r

    def test_repr_contains_agenttype(self, fake_provider_factory):
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="a", agenttype="critic")
        r = repr(agent)
        assert "critic" in r

    def test_repr_shows_rag_false(self, fake_provider_factory):
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="a")
        r = repr(agent)
        assert "rag=False" in r

    def test_repr_shows_rag_true(self, fake_provider_factory, fake_rag_factory):
        store = fake_rag_factory()
        agent = Agent(prompt="p", provider=fake_provider_factory([]), name="a", rag_store=store)
        r = repr(agent)
        assert "rag=True" in r


# ---------------------------------------------------------------------------
# InferenceResults: int indexing, string lookup, KeyError, best(), iter, len
# (lines 20, 24, 27, 33-36)
# ---------------------------------------------------------------------------

class TestInferenceResultsIndexing:
    def _make_results(self):
        return InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="agent_a", raw_answer="Answer A", confidence=0.7),
            AgentAnswer(agent_id="agent_b", raw_answer="Answer B", confidence=0.9),
        ])

    def test_int_indexing_first_element(self):
        results = self._make_results()
        assert results[0].agent_id == "agent_a"

    def test_int_indexing_second_element(self):
        results = self._make_results()
        assert results[1].agent_id == "agent_b"

    def test_string_indexing_by_agent_id(self):
        results = self._make_results()
        assert results["agent_a"].raw_answer == "Answer A"
        assert results["agent_b"].raw_answer == "Answer B"

    def test_key_error_for_unknown_agent(self):
        results = self._make_results()
        with pytest.raises(KeyError, match="nonexistent"):
            _ = results["nonexistent"]

    def test_len_returns_number_of_results(self):
        results = self._make_results()
        assert len(results) == 2

    def test_len_empty_results(self):
        results = InferenceResults(query="Q")
        assert len(results) == 0

    def test_iter_yields_all_results(self):
        results = self._make_results()
        items = list(results)
        assert len(items) == 2
        assert items[0].agent_id == "agent_a"
        assert items[1].agent_id == "agent_b"

    def test_iter_in_for_loop(self):
        results = self._make_results()
        collected = []
        for r in results:
            collected.append(r.agent_id)
        assert collected == ["agent_a", "agent_b"]


class TestInferenceResultsBest:
    def test_best_returns_highest_confidence(self):
        results = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="a", raw_answer="Low", confidence=0.3),
            AgentAnswer(agent_id="b", raw_answer="High", confidence=0.9),
            AgentAnswer(agent_id="c", raw_answer="Mid", confidence=0.6),
        ])
        best = results.best()
        assert best.agent_id == "b"
        assert best.confidence == 0.9

    def test_best_ignores_failed_results(self):
        results = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="a", raw_answer="Good", confidence=0.7),
            AgentAnswer(agent_id="b", raw_answer="Error", confidence=0.0, failed=True),
        ])
        best = results.best()
        assert best.agent_id == "a"

    def test_best_raises_when_all_failed(self):
        results = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="a", raw_answer="Err", confidence=0.0, failed=True),
            AgentAnswer(agent_id="b", raw_answer="Err", confidence=0.0, failed=True),
        ])
        with pytest.raises(ValueError, match="No successful results"):
            results.best()

    def test_best_raises_on_empty_results(self):
        results = InferenceResults(query="Q", results=[])
        with pytest.raises(ValueError, match="No successful results"):
            results.best()

    def test_best_single_successful_result(self):
        results = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="only", raw_answer="The answer", confidence=0.5),
        ])
        best = results.best()
        assert best.agent_id == "only"


# ---------------------------------------------------------------------------
# argument.py: failed target is skipped (line 22 branch)
# ---------------------------------------------------------------------------

class TestRunArgumentSkipsFailed:
    def test_failed_targets_are_skipped(self, fake_provider_factory):
        from amar.core.argument import run_argument

        prior = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="a", raw_answer="Good answer", confidence=0.8),
            AgentAnswer(agent_id="b", raw_answer="Error response", confidence=0.0, failed=True),
        ])
        # Agent b would critique agent a if it could; but agent a only sees non-failed targets
        provider_a = fake_provider_factory([
            '{"critic_agent_id":"a","target_agent_id":"b","issue_type":"logical","description":"d"}'
        ])
        # Agent b is failed so should produce 0 critiques against any target
        # We provide a fake provider for b that would produce a critique if called
        provider_b = fake_provider_factory([
            '{"critic_agent_id":"b","target_agent_id":"a","issue_type":"factual","description":"d"}'
        ])
        agent_a = Agent(prompt="p", provider=provider_a, name="a")
        agent_b = Agent(prompt="p", provider=provider_b, name="b")

        critiques = run_argument([agent_a, agent_b], prior, rules="Critique.")

        # agent_a critiques agent_b? No — agent_b's result is failed, so it's skipped
        # agent_b would critique agent_a, but b is NOT failed itself (only b's prior answer is)
        # Actually: each agent critiques OTHER agents' answers that are not failed
        # agent_a (not failed) will be critiqued by agent_b
        # agent_b (failed) will NOT be critiqued by agent_a
        # So only 1 critique: b critiques a
        assert len(critiques) == 1
        assert critiques[0].target_agent_id == "a"  # only a's answer is non-failed

    def test_provider_error_in_critique_is_swallowed(self, fake_provider_factory):
        from amar.core.argument import run_argument
        from amar.providers.base import ProviderError

        class BoomProvider:
            def complete(self, *a, **k):
                raise ProviderError("critique provider failed")

        prior = InferenceResults(query="Q", results=[
            AgentAnswer(agent_id="a", raw_answer="Answer A", confidence=0.8),
            AgentAnswer(agent_id="b", raw_answer="Answer B", confidence=0.7),
        ])
        agent_a = Agent(prompt="p", provider=BoomProvider(), name="a")
        agent_b = Agent(prompt="p", provider=BoomProvider(), name="b")

        # Both providers will raise; run_argument should swallow and return empty list
        critiques = run_argument([agent_a, agent_b], prior, rules="Critique.")
        assert critiques == []
