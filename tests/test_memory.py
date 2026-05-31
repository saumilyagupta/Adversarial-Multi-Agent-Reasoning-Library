# tests/test_memory.py
"""Tests for amar.core.memory - Memory and SharedMemory classes."""

import pytest
from amar.core.memory import Memory, MemoryEntry, SharedMemory


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class TestMemoryBasicOperations:
    def test_new_memory_is_empty(self):
        mem = Memory()
        assert len(mem) == 0
        assert not mem  # __bool__ on empty

    def test_add_increases_length(self):
        mem = Memory()
        mem.add("Q1", "A1")
        assert len(mem) == 1
        assert bool(mem)  # __bool__ on non-empty

    def test_add_stores_query_and_response(self):
        mem = Memory()
        mem.add("What is Python?", "A programming language.")
        history = mem.get_history()
        assert len(history) == 1
        assert history[0].query == "What is Python?"
        assert history[0].response == "A programming language."

    def test_add_with_metadata_stores_it(self):
        mem = Memory()
        mem.add("Q", "A", metadata={"confidence": 0.9, "agent": "a1"})
        entry = mem.get_history()[0]
        assert entry.metadata == {"confidence": 0.9, "agent": "a1"}

    def test_add_without_metadata_defaults_to_empty_dict(self):
        mem = Memory()
        mem.add("Q", "A")
        entry = mem.get_history()[0]
        assert entry.metadata == {}

    def test_entry_has_timestamp(self):
        from datetime import datetime
        mem = Memory()
        mem.add("Q", "A")
        entry = mem.get_history()[0]
        assert isinstance(entry.timestamp, datetime)

    def test_multiple_adds_in_order(self):
        mem = Memory()
        for i in range(5):
            mem.add(f"Q{i}", f"A{i}")
        history = mem.get_history()
        assert len(history) == 5
        assert [e.query for e in history] == [f"Q{i}" for i in range(5)]


class TestMemoryGetHistory:
    def test_get_history_all_entries(self):
        mem = Memory()
        mem.add("Q1", "A1")
        mem.add("Q2", "A2")
        history = mem.get_history()
        assert len(history) == 2

    def test_get_history_last_n(self):
        mem = Memory()
        for i in range(10):
            mem.add(f"Q{i}", f"A{i}")
        last3 = mem.get_history(last_n=3)
        assert len(last3) == 3
        # Should be the last 3 entries
        assert last3[0].query == "Q7"
        assert last3[1].query == "Q8"
        assert last3[2].query == "Q9"

    def test_get_history_last_n_returns_copy(self):
        mem = Memory()
        mem.add("Q", "A")
        h1 = mem.get_history()
        h1.clear()  # mutate the returned list
        assert len(mem) == 1  # original unchanged

    def test_get_history_last_n_more_than_available(self):
        mem = Memory()
        mem.add("Q1", "A1")
        result = mem.get_history(last_n=100)
        assert len(result) == 1


class TestMemoryEviction:
    def test_fifo_eviction_when_over_max(self):
        mem = Memory(max_entries=3)
        for i in range(5):
            mem.add(f"Q{i}", f"A{i}")
        history = mem.get_history()
        assert len(history) == 3
        # Oldest entries evicted; keep Q2, Q3, Q4
        assert history[0].query == "Q2"
        assert history[2].query == "Q4"

    def test_eviction_at_exact_boundary(self):
        mem = Memory(max_entries=2)
        mem.add("Q0", "A0")
        mem.add("Q1", "A1")
        assert len(mem) == 2
        mem.add("Q2", "A2")  # triggers eviction
        assert len(mem) == 2
        assert mem.get_history()[0].query == "Q1"
        assert mem.get_history()[1].query == "Q2"


class TestMemoryContextString:
    def test_empty_memory_returns_empty_string(self):
        mem = Memory()
        assert mem.get_context_string() == ""

    def test_context_string_contains_query_and_response(self):
        mem = Memory()
        mem.add("What is Python?", "A programming language.")
        ctx = mem.get_context_string()
        assert "What is Python?" in ctx
        assert "A programming language." in ctx

    def test_context_string_header(self):
        mem = Memory()
        mem.add("Q", "A")
        ctx = mem.get_context_string()
        assert "Previous Conversation" in ctx

    def test_context_string_last_n_limits_entries(self):
        mem = Memory()
        for i in range(10):
            mem.add(f"Q{i}", f"A{i}")
        ctx = mem.get_context_string(last_n=2)
        # Only last 2 entries should appear
        assert "Q8" in ctx
        assert "Q9" in ctx
        assert "Q0" not in ctx

    def test_context_string_default_last_5(self):
        mem = Memory()
        for i in range(8):
            mem.add(f"Q{i}", f"A{i}")
        ctx = mem.get_context_string()  # default last_n=5
        assert "Q3" in ctx
        assert "Q7" in ctx
        assert "Q0" not in ctx
        assert "Q1" not in ctx
        assert "Q2" not in ctx

    def test_context_string_multiple_entries_format(self):
        mem = Memory()
        mem.add("First question", "First answer")
        mem.add("Second question", "Second answer")
        ctx = mem.get_context_string()
        assert ctx.index("First question") < ctx.index("Second question")


class TestMemoryClear:
    def test_clear_empties_history(self):
        mem = Memory()
        mem.add("Q", "A")
        mem.clear()
        assert len(mem) == 0
        assert mem.get_context_string() == ""

    def test_clear_then_add(self):
        mem = Memory()
        mem.add("Q1", "A1")
        mem.clear()
        mem.add("Q2", "A2")
        assert len(mem) == 1
        assert mem.get_history()[0].query == "Q2"


# ---------------------------------------------------------------------------
# SharedMemory
# ---------------------------------------------------------------------------

class TestSharedMemoryBasicOperations:
    def test_shared_memory_add_with_agent_id(self):
        shared = SharedMemory()
        shared.add("What is AI?", "Artificial intelligence.", agent_id="agent_1")
        history = shared.get_history()
        assert len(history) == 1
        assert history[0].metadata["agent_id"] == "agent_1"

    def test_shared_memory_default_agent_id(self):
        shared = SharedMemory()
        shared.add("Q", "A")
        entry = shared.get_history()[0]
        assert entry.metadata["agent_id"] == "unknown"

    def test_shared_memory_preserves_extra_metadata(self):
        shared = SharedMemory()
        shared.add("Q", "A", agent_id="a1", metadata={"confidence": 0.8})
        entry = shared.get_history()[0]
        assert entry.metadata["agent_id"] == "a1"
        assert entry.metadata["confidence"] == 0.8

    def test_shared_memory_multiple_agents(self):
        shared = SharedMemory()
        shared.add("Q1", "A1", agent_id="agent_a")
        shared.add("Q2", "A2", agent_id="agent_b")
        shared.add("Q3", "A3", agent_id="agent_a")
        assert len(shared) == 3

    def test_shared_memory_inherits_len(self):
        shared = SharedMemory()
        assert len(shared) == 0
        shared.add("Q", "A", agent_id="a")
        assert len(shared) == 1


class TestSharedMemoryContextString:
    def test_empty_shared_memory_returns_empty_string(self):
        shared = SharedMemory()
        assert shared.get_context_string() == ""

    def test_context_string_has_shared_header(self):
        shared = SharedMemory()
        shared.add("Q", "A", agent_id="a1")
        ctx = shared.get_context_string()
        assert "Shared Conversation History" in ctx

    def test_context_string_includes_agent_attribution(self):
        shared = SharedMemory()
        shared.add("What is Python?", "A language.", agent_id="expert_agent")
        ctx = shared.get_context_string()
        assert "expert_agent" in ctx
        assert "What is Python?" in ctx
        assert "A language." in ctx

    def test_context_string_multi_agent_attribution(self):
        shared = SharedMemory()
        shared.add("Q1", "Response from A", agent_id="agent_a")
        shared.add("Q2", "Response from B", agent_id="agent_b")
        ctx = shared.get_context_string()
        assert "agent_a" in ctx
        assert "agent_b" in ctx

    def test_context_string_last_n_limits(self):
        shared = SharedMemory()
        for i in range(8):
            shared.add(f"Q{i}", f"A{i}", agent_id=f"ag{i}")
        ctx = shared.get_context_string(last_n=2)
        assert "Q6" in ctx
        assert "Q7" in ctx
        assert "Q0" not in ctx

    def test_unknown_agent_id_shown_as_unknown(self):
        shared = SharedMemory()
        # Add entry without agent_id metadata to test fallback
        from amar.core.memory import MemoryEntry
        # Manually add an entry with empty metadata to simulate missing agent_id
        entry = MemoryEntry(query="Q", response="R", metadata={})
        shared._history.append(entry)
        ctx = shared.get_context_string()
        assert "unknown" in ctx


class TestSharedMemoryGetByAgent:
    def test_get_by_agent_returns_only_that_agents_entries(self):
        shared = SharedMemory()
        shared.add("Q1", "A1", agent_id="agent_a")
        shared.add("Q2", "A2", agent_id="agent_b")
        shared.add("Q3", "A3", agent_id="agent_a")

        results_a = shared.get_by_agent("agent_a")
        assert len(results_a) == 2
        assert all(e.metadata["agent_id"] == "agent_a" for e in results_a)
        assert results_a[0].query == "Q1"
        assert results_a[1].query == "Q3"

    def test_get_by_agent_returns_empty_for_unknown_agent(self):
        shared = SharedMemory()
        shared.add("Q", "A", agent_id="agent_a")
        results = shared.get_by_agent("nonexistent_agent")
        assert results == []

    def test_get_by_agent_empty_shared_memory(self):
        shared = SharedMemory()
        results = shared.get_by_agent("any_agent")
        assert results == []

    def test_get_by_agent_all_same_agent(self):
        shared = SharedMemory()
        for i in range(5):
            shared.add(f"Q{i}", f"A{i}", agent_id="solo_agent")
        results = shared.get_by_agent("solo_agent")
        assert len(results) == 5


class TestSharedMemoryInheritedFeatures:
    def test_shared_memory_eviction(self):
        shared = SharedMemory(max_entries=2)
        shared.add("Q0", "A0", agent_id="a")
        shared.add("Q1", "A1", agent_id="b")
        shared.add("Q2", "A2", agent_id="a")  # triggers eviction
        assert len(shared) == 2
        history = shared.get_history()
        assert history[0].query == "Q1"

    def test_shared_memory_clear(self):
        shared = SharedMemory()
        shared.add("Q", "A", agent_id="a")
        shared.clear()
        assert len(shared) == 0
        assert shared.get_by_agent("a") == []


# ---------------------------------------------------------------------------
# MemoryEntry dataclass
# ---------------------------------------------------------------------------

class TestMemoryEntry:
    def test_memory_entry_fields(self):
        entry = MemoryEntry(query="Q", response="R")
        assert entry.query == "Q"
        assert entry.response == "R"
        assert isinstance(entry.metadata, dict)
        assert entry.metadata == {}

    def test_memory_entry_with_custom_metadata(self):
        entry = MemoryEntry(query="Q", response="R", metadata={"key": "value"})
        assert entry.metadata["key"] == "value"
