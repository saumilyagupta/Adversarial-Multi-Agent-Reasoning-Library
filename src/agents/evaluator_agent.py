"""Evaluator agent for final synthesis and verdict generation."""

from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from .base_agent import BaseAgent
from schemas.models import AgentAnswer, CritiquePacket, Verdict
from llm.llm import LLM
from RAG.faiss_store import FAISSStore
from prompts.templates import EVALUATOR_PROMPT


class EvaluatorAgent(BaseAgent):
    """
    Evaluator agent that synthesizes the final verdict.
    
    The evaluator has full visibility into:
    - The original query
    - All raw agent answers
    - All critiques and their severity
    
    It acts as a decision-maker, not a participant:
    - Validates or rejects critiques
    - Resolves conflicting claims
    - Merges the strongest elements of answers
    - Produces a single refined response with confidence
    """
    
    def __init__(
        self,
        agent_id: str = "evaluator",
        llm: LLM = None,
        prompt_template: Optional[str] = None,
        rag_store: Optional[FAISSStore] = None,
        temperature: float = 0.3,
    ):
        """
        Initialize the evaluator agent.
        
        Args:
            agent_id: Unique identifier (default: "evaluator")
            llm: LLM instance for generation
            prompt_template: Custom system prompt
            rag_store: Optional RAG store for additional verification
            temperature: Low temperature for consistent synthesis
        """
        super().__init__(
            agent_id=agent_id,
            llm=llm,
            prompt_template=prompt_template or EVALUATOR_PROMPT,
            rag_store=rag_store,
            temperature=temperature,
        )
    
    def generate(
        self,
        query: str,
        answers: list[AgentAnswer] = None,
        critique_packets: list[CritiquePacket] = None,
        use_rag: bool = True,
        rag_k: int = 3,
        **kwargs,
    ) -> Verdict:
        """
        Generate the final verdict from answers and critiques.
        
        Args:
            query: The original user query
            answers: List of AgentAnswer objects from answer agents
            critique_packets: List of CritiquePacket objects
            use_rag: Whether to use RAG for verification
            rag_k: Number of RAG results
            
        Returns:
            Final Verdict object
        """
        answers = answers or []
        critique_packets = critique_packets or []
        
        # Retrieve additional context if needed
        context = []
        if use_rag and self.rag_store:
            context = self.retrieve_context(query=query, k=rag_k)
        
        # Build the evaluation request
        user_message = self._format_evaluation_request(
            query, answers, critique_packets
        )
        
        # Build messages and call LLM
        messages = self._build_messages(
            user_content=user_message,
            context=context,
        )
        
        response = self._call_llm(messages)
        
        # Parse verdict
        return self._parse_verdict(response, query, answers)
    
    def _format_evaluation_request(
        self,
        query: str,
        answers: list[AgentAnswer],
        critique_packets: list[CritiquePacket],
    ) -> str:
        """Format the evaluation request with all evidence."""
        
        # Format answers section
        answers_section = ""
        for i, answer in enumerate(answers, 1):
            assumptions = "\n".join(
                f"    - {a}" for a in answer.assumptions
            ) if answer.assumptions else "    (none stated)"
            
            answers_section += f"""
### Answer {i} (Agent: {answer.agent_id}, Confidence: {answer.confidence:.1%})
{answer.raw_answer}

**Assumptions:**
{assumptions}

**Reasoning:**
{answer.reasoning if answer.reasoning else "(not provided)"}

---
"""
        
        # Format critiques section
        critiques_section = ""
        for packet in critique_packets:
            if packet.critiques:
                critiques_section += f"\n### Critiques for {packet.target_agent_id}:\n"
                for critique in packet.critiques:
                    critiques_section += f"""
- **[{critique.issue_type.value.upper()}] [{critique.severity.value.upper()}]** (by {critique.critic_agent_id})
  Issue: {critique.description}
  {"Evidence: " + critique.evidence if critique.evidence else ""}
  {"Suggested Fix: " + critique.suggested_fix if critique.suggested_fix else ""}
"""
        
        if not critiques_section:
            critiques_section = "\n(No critiques submitted)\n"
        
        return f"""## Original Question
{query}

## Agent Answers
{answers_section}

## Critiques Received
{critiques_section}

## Your Task as Evaluator
Synthesize a final answer by:
1. Evaluating each answer's strengths and weaknesses
2. Validating or rejecting each critique with reasoning
3. Resolving any conflicting claims between answers
4. Merging the best elements into a refined response

Respond with a JSON object:
{{
    "final_answer": "Your synthesized, refined answer",
    "reasoning": "Detailed explanation of how you reached this verdict",
    "confidence": 0.0-1.0 (overall confidence in this verdict),
    "accepted_critiques": ["List of critiques you accepted and why"],
    "rejected_critiques": ["List of critiques you rejected and why"],
    "contributing_agents": ["IDs of agents whose answers contributed"]
}}

Be authoritative but fair. Your verdict is final."""
    
    def _parse_verdict(
        self,
        response: dict,
        query: str,
        answers: list[AgentAnswer],
    ) -> Verdict:
        """
        Parse LLM response into a Verdict object.
        
        Args:
            response: Raw LLM response
            query: Original query
            answers: Original answers
            
        Returns:
            Verdict object
        """
        content = response.get("final_response", response.get("reasoning", ""))
        parsed = self._parse_json_response(content)
        
        # Collect all sources from answers
        all_sources = []
        for answer in answers:
            all_sources.extend(answer.sources)
        all_sources = list(set(all_sources))
        
        if parsed:
            return Verdict(
                query=query,
                final_answer=parsed.get("final_answer", content),
                reasoning=parsed.get("reasoning", response.get("reasoning", "")),
                confidence=min(max(parsed.get("confidence", 0.5), 0.0), 1.0),
                sources_used=all_sources,
                accepted_critiques=parsed.get("accepted_critiques", []),
                rejected_critiques=parsed.get("rejected_critiques", []),
                contributing_agents=parsed.get(
                    "contributing_agents",
                    [a.agent_id for a in answers]
                ),
            )
        
        # Fallback: create verdict from raw response
        return Verdict(
            query=query,
            final_answer=content,
            reasoning=response.get("reasoning", ""),
            confidence=0.5,
            sources_used=all_sources,
            accepted_critiques=[],
            rejected_critiques=[],
            contributing_agents=[a.agent_id for a in answers],
        )
    
    def evaluate(
        self,
        query: str,
        answers: list[AgentAnswer],
        critique_packets: list[CritiquePacket],
    ) -> Verdict:
        """
        Alias for generate() with clearer naming.
        
        Args:
            query: Original question
            answers: List of agent answers
            critique_packets: List of critique packets
            
        Returns:
            Final Verdict
        """
        return self.generate(
            query=query,
            answers=answers,
            critique_packets=critique_packets,
        )


