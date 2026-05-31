"""Critic agent for structured adversarial critique."""

from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from .base_agent import BaseAgent
from schemas.models import AgentAnswer, Critique, IssueType, CritiqueSeverity
from llm.llm import LLM
from RAG.faiss_store import FAISSStore
from prompts.templates import (
    CRITIC_LOGICAL_PROMPT,
    CRITIC_FACTUAL_PROMPT,
    CRITIC_COMPLETENESS_PROMPT,
)


class CriticAgent(BaseAgent):
    """
    Critic agent that provides structured adversarial critique.
    
    Each critic focuses on a specific dimension:
    - Logical: Find logical inconsistencies and fallacies
    - Factual: Verify factual accuracy against known sources
    - Completeness: Identify missing assumptions and edge cases
    
    Critics do NOT rewrite answers - they only identify issues.
    """
    
    DIMENSION_PROMPTS = {
        IssueType.LOGICAL: CRITIC_LOGICAL_PROMPT,
        IssueType.FACTUAL: CRITIC_FACTUAL_PROMPT,
        IssueType.COMPLETENESS: CRITIC_COMPLETENESS_PROMPT,
    }
    
    def __init__(
        self,
        agent_id: str,
        llm: LLM,
        focus_dimension: IssueType,
        prompt_template: Optional[str] = None,
        rag_store: Optional[FAISSStore] = None,
        temperature: float = 0.5,
    ):
        """
        Initialize the critic agent.
        
        Args:
            agent_id: Unique identifier for this critic
            llm: LLM instance for generation
            focus_dimension: The dimension this critic focuses on
            prompt_template: Custom system prompt (uses default for dimension if None)
            rag_store: Optional FAISS store for fact verification
            temperature: Generation temperature (lower for more consistent critique)
        """
        default_prompt = self.DIMENSION_PROMPTS.get(
            focus_dimension,
            CRITIC_LOGICAL_PROMPT
        )
        
        super().__init__(
            agent_id=agent_id,
            llm=llm,
            prompt_template=prompt_template or default_prompt,
            rag_store=rag_store,
            temperature=temperature,
        )
        
        self.focus_dimension = focus_dimension
    
    def generate(
        self,
        query: str,
        target_answer: AgentAnswer = None,
        use_rag: bool = True,
        rag_k: int = 3,
        **kwargs,
    ) -> list[Critique]:
        """
        Generate critiques for a target answer.
        
        Args:
            query: The original question
            target_answer: The answer to critique
            use_rag: Whether to use RAG for fact verification
            rag_k: Number of RAG results for verification
            
        Returns:
            List of Critique objects
        """
        if target_answer is None:
            raise ValueError("target_answer is required for critic agents")
        
        # Retrieve context for verification if enabled
        context = []
        if use_rag and self.rag_store:
            # Search based on both query and answer for better verification
            query_context = self.retrieve_context(query=query, k=rag_k)
            answer_context = self.retrieve_context(
                query=target_answer.raw_answer[:500],  # First 500 chars
                k=rag_k,
            )
            context = list(set(query_context + answer_context))
        
        # Build the critique request
        user_message = self._format_critique_request(query, target_answer)
        
        # Build messages and call LLM
        messages = self._build_messages(
            user_content=user_message,
            context=context,
        )
        
        response = self._call_llm(messages)
        
        # Parse critiques
        return self._parse_critiques(response, target_answer)
    
    def _format_critique_request(
        self,
        query: str,
        target_answer: AgentAnswer,
    ) -> str:
        """Format the critique request message."""
        assumptions_text = "\n".join(
            f"  - {a}" for a in target_answer.assumptions
        ) if target_answer.assumptions else "  (none stated)"
        
        return f"""## Original Question
{query}

## Answer to Critique (from Agent: {target_answer.agent_id})
{target_answer.raw_answer}

## Stated Assumptions
{assumptions_text}

## Agent's Confidence
{target_answer.confidence:.1%}

## Your Task
Analyze this answer focusing on {self.focus_dimension.value} issues.

Respond with a JSON object:
{{
    "critiques": [
        {{
            "issue": "Clear description of the specific issue found",
            "severity": "low|medium|high|critical",
            "evidence": "Evidence or reasoning supporting this critique",
            "suggested_fix": "How this could be addressed (optional)"
        }}
    ],
    "overall_assessment": "Brief summary of your findings"
}}

Rules:
- Do NOT rewrite the answer
- Do NOT agree by default - be genuinely critical
- Provide concrete, specific issues
- If no issues found, return an empty critiques list"""
    
    def _parse_critiques(
        self,
        response: dict,
        target_answer: AgentAnswer,
    ) -> list[Critique]:
        """
        Parse LLM response into Critique objects.
        
        Args:
            response: Raw LLM response
            target_answer: The answer that was critiqued
            
        Returns:
            List of Critique objects
        """
        content = response.get("final_response", response.get("reasoning", ""))
        parsed = self._parse_json_response(content)
        
        critiques = []
        raw_critiques = parsed.get("critiques", [])
        
        for i, raw in enumerate(raw_critiques):
            if isinstance(raw, dict) and raw.get("issue"):
                # Parse severity
                severity_str = raw.get("severity", "medium").lower()
                severity_map = {
                    "low": CritiqueSeverity.LOW,
                    "medium": CritiqueSeverity.MEDIUM,
                    "high": CritiqueSeverity.HIGH,
                    "critical": CritiqueSeverity.CRITICAL,
                }
                severity = severity_map.get(severity_str, CritiqueSeverity.MEDIUM)
                
                critiques.append(Critique(
                    critic_agent_id=self.agent_id,
                    target_agent_id=target_answer.agent_id,
                    issue_type=self.focus_dimension,
                    description=raw.get("issue", ""),
                    suggested_fix=raw.get("suggested_fix"),
                    severity=severity,
                    evidence=raw.get("evidence"),
                ))
        
        return critiques
    
    def critique_answer(
        self,
        query: str,
        target_answer: AgentAnswer,
        use_rag: bool = True,
    ) -> list[Critique]:
        """
        Alias for generate() with clearer naming.
        
        Args:
            query: Original question
            target_answer: Answer to critique
            use_rag: Whether to use RAG
            
        Returns:
            List of Critique objects
        """
        return self.generate(
            query=query,
            target_answer=target_answer,
            use_rag=use_rag,
        )


def create_critic_panel(
    llm: LLM,
    rag_store: Optional[FAISSStore] = None,
    prefix: str = "critic",
) -> list[CriticAgent]:
    """
    Create a panel of critics covering all dimensions.
    
    Args:
        llm: LLM instance to use
        rag_store: Optional RAG store for verification
        prefix: Prefix for agent IDs
        
    Returns:
        List of CriticAgent instances
    """
    return [
        CriticAgent(
            agent_id=f"{prefix}_logical",
            llm=llm,
            focus_dimension=IssueType.LOGICAL,
            rag_store=rag_store,
        ),
        CriticAgent(
            agent_id=f"{prefix}_factual",
            llm=llm,
            focus_dimension=IssueType.FACTUAL,
            rag_store=rag_store,
        ),
        CriticAgent(
            agent_id=f"{prefix}_completeness",
            llm=llm,
            focus_dimension=IssueType.COMPLETENESS,
            rag_store=rag_store,
        ),
    ]


