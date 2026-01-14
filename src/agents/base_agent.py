"""Base agent class with RAG integration."""

import json
from abc import ABC, abstractmethod
from typing import Optional, Any

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm.llm import LLM
from RAG.faiss_store import FAISSStore


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the adversarial pipeline.
    
    Provides common functionality for:
    - LLM interaction
    - RAG context retrieval
    - Structured output parsing
    """
    
    def __init__(
        self,
        agent_id: str,
        llm: LLM,
        prompt_template: str,
        rag_store: Optional[FAISSStore] = None,
        temperature: float = 0.7,
    ):
        """
        Initialize the base agent.
        
        Args:
            agent_id: Unique identifier for this agent
            llm: LLM instance for generation
            prompt_template: System prompt template for this agent
            rag_store: Optional FAISS store for RAG
            temperature: Generation temperature (not used by all LLM backends)
        """
        self.agent_id = agent_id
        self.llm = llm
        self.prompt_template = prompt_template
        self.rag_store = rag_store
        self.temperature = temperature
    
    def retrieve_context(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.3,
    ) -> list[str]:
        """
        Retrieve relevant context from the RAG store.
        
        Args:
            query: Query to search for
            k: Number of results to retrieve
            score_threshold: Minimum similarity score
            
        Returns:
            List of relevant text snippets
        """
        if self.rag_store is None:
            return []
        
        results = self.rag_store.search(
            query=query,
            k=k,
            score_threshold=score_threshold,
        )
        
        return [r.content for r in results]
    
    def retrieve_context_with_sources(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.3,
    ) -> list[tuple[str, str]]:
        """
        Retrieve context with source information.
        
        Args:
            query: Query to search for
            k: Number of results
            score_threshold: Minimum similarity score
            
        Returns:
            List of (content, source) tuples
        """
        if self.rag_store is None:
            return []
        
        results = self.rag_store.search(
            query=query,
            k=k,
            score_threshold=score_threshold,
        )
        
        return [(r.content, r.source) for r in results]
    
    def _build_messages(
        self,
        user_content: str,
        system_override: Optional[str] = None,
        context: Optional[list[str]] = None,
    ) -> list[dict[str, str]]:
        """
        Build chat messages for LLM.
        
        Args:
            user_content: User message content
            system_override: Override the default system prompt
            context: RAG context to include
            
        Returns:
            List of message dicts
        """
        system_prompt = system_override or self.prompt_template
        
        # Inject context into system prompt if available
        if context:
            context_text = "\n\n---\n\n".join(context)
            system_prompt = f"{system_prompt}\n\n## Relevant Context:\n{context_text}"
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    
    def _call_llm(self, messages: list[dict[str, str]]) -> dict:
        """
        Call the LLM and return the response.
        
        Args:
            messages: Chat messages
            
        Returns:
            LLM response dict with 'reasoning' and 'final_response'
        """
        return self.llm.infer(messages)
    
    def _parse_json_response(self, response: str, default: dict = None) -> dict:
        """
        Parse a JSON response from the LLM.
        
        Args:
            response: Raw LLM response
            default: Default value if parsing fails
            
        Returns:
            Parsed dict or default
        """
        default = default or {}
        
        # Try to extract JSON from the response
        try:
            # First try direct parsing
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # Try to find JSON in markdown code block
        import re
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Try to find JSON object anywhere in the response
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return default
    
    @abstractmethod
    def generate(self, query: str, **kwargs) -> Any:
        """
        Generate a response for the given query.
        
        Args:
            query: Input query
            **kwargs: Additional arguments
            
        Returns:
            Agent-specific response object
        """
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(agent_id='{self.agent_id}')"


