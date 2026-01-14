"""Answer agent for independent answer generation."""

from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from .base_agent import BaseAgent
from schemas.models import AgentAnswer
from llm.llm import LLM
from RAG.faiss_store import FAISSStore
from prompts.templates import ANSWER_AGENT_PROMPT


class AnswerAgent(BaseAgent):
    """
    Independent answer agent that generates answers with explicit assumptions.
    
    Each answer agent operates in isolation, using its own prompt and RAG sources
    to generate a structured response with confidence scores and assumptions.
    """
    
    def __init__(
        self,
        agent_id: str,
        llm: LLM,
        prompt_template: Optional[str] = None,
        rag_store: Optional[FAISSStore] = None,
        temperature: float = 0.7,
    ):
        """
        Initialize the answer agent.
        
        Args:
            agent_id: Unique identifier for this agent
            llm: LLM instance for generation
            prompt_template: Custom system prompt (uses default if None)
            rag_store: Optional FAISS store for RAG
            temperature: Generation temperature
        """
        super().__init__(
            agent_id=agent_id,
            llm=llm,
            prompt_template=prompt_template or ANSWER_AGENT_PROMPT,
            rag_store=rag_store,
            temperature=temperature,
        )
    
    def generate(
        self,
        query: str,
        use_rag: bool = True,
        rag_k: int = 5,
    ) -> AgentAnswer:
        """
        Generate an independent answer for the query.
        
        Args:
            query: The user's question
            use_rag: Whether to use RAG for context
            rag_k: Number of RAG results to retrieve
            
        Returns:
            AgentAnswer with answer, assumptions, confidence, and sources
        """
        # Retrieve context if RAG is enabled
        context = []
        sources = []
        
        if use_rag and self.rag_store:
            context_with_sources = self.retrieve_context_with_sources(
                query=query,
                k=rag_k,
            )
            context = [c for c, s in context_with_sources]
            sources = list(set(s for c, s in context_with_sources if s))
        
        # Build the user message with output format instructions
        user_message = self._format_user_message(query)
        
        # Build messages and call LLM
        messages = self._build_messages(
            user_content=user_message,
            context=context,
        )
        
        response = self._call_llm(messages)
        
        # Parse the response
        return self._parse_answer(response, query, sources)
    
    def _format_user_message(self, query: str) -> str:
        """Format the user message with output instructions."""
        return f"""## Question
{query}

## Instructions
Analyze this question carefully and provide your answer.

Respond with a JSON object containing:
{{
    "answer": "Your detailed answer to the question",
    "assumptions": ["List of explicit assumptions you made"],
    "confidence": 0.0-1.0 (your confidence in this answer),
    "reasoning": "Your step-by-step reasoning process"
}}

Be thorough but concise. Make all assumptions explicit."""
    
    def _parse_answer(
        self,
        response: dict,
        query: str,
        sources: list[str],
    ) -> AgentAnswer:
        """
        Parse the LLM response into an AgentAnswer.
        
        Args:
            response: Raw LLM response dict
            query: Original query
            sources: RAG sources used
            
        Returns:
            Structured AgentAnswer
        """
        # Get the final response content
        content = response.get("final_response", response.get("reasoning", ""))
        
        # Try to parse as JSON
        parsed = self._parse_json_response(content)
        
        if parsed:
            return AgentAnswer(
                agent_id=self.agent_id,
                raw_answer=parsed.get("answer", content),
                assumptions=parsed.get("assumptions", []),
                confidence=min(max(parsed.get("confidence", 0.5), 0.0), 1.0),
                sources=sources,
                reasoning=parsed.get("reasoning", response.get("reasoning", "")),
            )
        
        # Fallback: use raw response
        return AgentAnswer(
            agent_id=self.agent_id,
            raw_answer=content,
            assumptions=[],
            confidence=0.5,
            sources=sources,
            reasoning=response.get("reasoning", ""),
        )


