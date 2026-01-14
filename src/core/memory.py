"""Memory system for agents - conversation history and shared memory."""

from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MemoryEntry:
    """A single memory entry with query and response."""
    query: str
    response: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)


class Memory:
    """
    Conversation memory for an agent.
    
    Stores query/response pairs and provides context for future queries.
    
    Example:
        memory = Memory()
        memory.add("What is Python?", "Python is a programming language...")
        context = memory.get_context_string()
    """
    
    def __init__(self, max_entries: int = 100):
        """
        Initialize memory.
        
        Args:
            max_entries: Maximum number of entries to keep (FIFO eviction)
        """
        self.max_entries = max_entries
        self._history: list[MemoryEntry] = []
    
    def add(self, query: str, response: str, metadata: dict = None) -> None:
        """
        Add a query/response pair to memory.
        
        Args:
            query: The user's query
            response: The agent's response
            metadata: Optional metadata (agent_id, confidence, etc.)
        """
        entry = MemoryEntry(
            query=query,
            response=response,
            metadata=metadata or {}
        )
        self._history.append(entry)
        
        # Evict old entries if over limit
        if len(self._history) > self.max_entries:
            self._history = self._history[-self.max_entries:]
    
    def get_history(self, last_n: Optional[int] = None) -> list[MemoryEntry]:
        """
        Get conversation history.
        
        Args:
            last_n: Only return last N entries (all if None)
            
        Returns:
            List of MemoryEntry objects
        """
        if last_n is None:
            return self._history.copy()
        return self._history[-last_n:]
    
    def get_context_string(self, last_n: int = 5) -> str:
        """
        Get memory as a formatted string for prompt injection.
        
        Args:
            last_n: Number of recent entries to include
            
        Returns:
            Formatted string of conversation history
        """
        entries = self.get_history(last_n)
        
        if not entries:
            return ""
        
        parts = ["## Previous Conversation:"]
        for entry in entries:
            parts.append(f"\nUser: {entry.query}")
            parts.append(f"Assistant: {entry.response}")
        
        return "\n".join(parts)
    
    def clear(self) -> None:
        """Clear all memory."""
        self._history = []
    
    def __len__(self) -> int:
        return len(self._history)
    
    def __bool__(self) -> bool:
        return len(self._history) > 0


class SharedMemory(Memory):
    """
    Shared memory pool that multiple agents can access.
    
    Includes agent attribution for each entry.
    
    Example:
        shared = SharedMemory()
        agent1.shared_memory = shared
        agent2.shared_memory = shared
        # Both agents can now see each other's conversation history
    """
    
    def add(
        self,
        query: str,
        response: str,
        agent_id: str = "unknown",
        metadata: dict = None
    ) -> None:
        """
        Add entry with agent attribution.
        
        Args:
            query: The query
            response: The response  
            agent_id: ID of the agent that generated this
            metadata: Additional metadata
        """
        meta = metadata or {}
        meta["agent_id"] = agent_id
        super().add(query, response, meta)
    
    def get_context_string(self, last_n: int = 5) -> str:
        """
        Get shared memory as formatted string with agent attribution.
        
        Args:
            last_n: Number of recent entries
            
        Returns:
            Formatted string with agent IDs
        """
        entries = self.get_history(last_n)
        
        if not entries:
            return ""
        
        parts = ["## Shared Conversation History:"]
        for entry in entries:
            agent = entry.metadata.get("agent_id", "unknown")
            parts.append(f"\nUser: {entry.query}")
            parts.append(f"Agent [{agent}]: {entry.response}")
        
        return "\n".join(parts)
    
    def get_by_agent(self, agent_id: str) -> list[MemoryEntry]:
        """
        Get entries from a specific agent.
        
        Args:
            agent_id: Agent ID to filter by
            
        Returns:
            List of entries from that agent
        """
        return [
            e for e in self._history 
            if e.metadata.get("agent_id") == agent_id
        ]


