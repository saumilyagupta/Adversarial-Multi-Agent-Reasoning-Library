"""Argument layer for critique routing and normalization."""

from typing import Optional
from collections import defaultdict

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from schemas.models import (
    AgentAnswer,
    Critique,
    CritiquePacket,
    IssueType,
    CritiqueSeverity,
)
from agents.critic_agent import CriticAgent
from llm.llm import LLM


class ArgumentLayer:
    """
    Routes answers to critics and normalizes critiques.
    
    Responsibilities:
    - Route each answer to appropriate critic agents
    - Collect and organize critiques by target
    - Optionally deduplicate overlapping critiques
    - Rank issues by severity
    - Remove stylistic noise
    """
    
    def __init__(
        self,
        critics: list[CriticAgent],
        deduplicate: bool = True,
        min_severity: CritiqueSeverity = CritiqueSeverity.LOW,
    ):
        """
        Initialize the argument layer.
        
        Args:
            critics: List of critic agents to use
            deduplicate: Whether to deduplicate similar critiques
            min_severity: Minimum severity to include
        """
        self.critics = critics
        self.deduplicate = deduplicate
        self.min_severity = min_severity
        
        # Severity ordering for comparisons
        self._severity_order = {
            CritiqueSeverity.LOW: 0,
            CritiqueSeverity.MEDIUM: 1,
            CritiqueSeverity.HIGH: 2,
            CritiqueSeverity.CRITICAL: 3,
        }
    
    def process_answers(
        self,
        query: str,
        answers: list[AgentAnswer],
        cross_critique: bool = True,
    ) -> list[CritiquePacket]:
        """
        Process all answers through the critique pipeline.
        
        Args:
            query: The original query
            answers: List of answers to critique
            cross_critique: Whether critics should critique answers from other agents
            
        Returns:
            List of CritiquePacket objects, one per answer
        """
        critique_packets = []
        
        for answer in answers:
            critiques = []
            
            # Get critiques from each critic
            for critic in self.critics:
                try:
                    critic_output = critic.critique_answer(
                        query=query,
                        target_answer=answer,
                    )
                    critiques.extend(critic_output)
                except Exception as e:
                    print(f"Warning: Critic {critic.agent_id} failed: {e}")
            
            # Filter by minimum severity
            critiques = self._filter_by_severity(critiques)
            
            # Deduplicate if enabled
            if self.deduplicate:
                critiques = self._deduplicate_critiques(critiques)
            
            # Sort by severity (critical first)
            critiques = self._sort_by_severity(critiques)
            
            critique_packets.append(CritiquePacket(
                target_agent_id=answer.agent_id,
                target_answer=answer,
                critiques=critiques,
            ))
        
        return critique_packets
    
    def _filter_by_severity(self, critiques: list[Critique]) -> list[Critique]:
        """Filter critiques by minimum severity threshold."""
        min_order = self._severity_order[self.min_severity]
        return [
            c for c in critiques
            if self._severity_order[c.severity] >= min_order
        ]
    
    def _sort_by_severity(self, critiques: list[Critique]) -> list[Critique]:
        """Sort critiques by severity (critical first)."""
        return sorted(
            critiques,
            key=lambda c: self._severity_order[c.severity],
            reverse=True,
        )
    
    def _deduplicate_critiques(self, critiques: list[Critique]) -> list[Critique]:
        """
        Remove duplicate or highly similar critiques.
        
        Uses a simple heuristic based on issue type and description similarity.
        """
        if not critiques:
            return []
        
        # Group by issue type
        by_type: dict[IssueType, list[Critique]] = defaultdict(list)
        for critique in critiques:
            by_type[critique.issue_type].append(critique)
        
        deduplicated = []
        
        for issue_type, type_critiques in by_type.items():
            seen_descriptions = []
            
            for critique in type_critiques:
                # Simple similarity check - could be enhanced with embeddings
                is_duplicate = False
                desc_lower = critique.description.lower()
                
                for seen in seen_descriptions:
                    # Check for significant overlap
                    if self._text_similarity(desc_lower, seen) > 0.7:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    deduplicated.append(critique)
                    seen_descriptions.append(desc_lower)
        
        return deduplicated
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        Simple word-based Jaccard similarity.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0 and 1
        """
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
    
    def get_summary(self, packets: list[CritiquePacket]) -> dict:
        """
        Get a summary of all critiques.
        
        Args:
            packets: List of critique packets
            
        Returns:
            Summary dict with counts and highlights
        """
        total_critiques = 0
        by_severity = defaultdict(int)
        by_type = defaultdict(int)
        critical_issues = []
        
        for packet in packets:
            for critique in packet.critiques:
                total_critiques += 1
                by_severity[critique.severity.value] += 1
                by_type[critique.issue_type.value] += 1
                
                if critique.severity == CritiqueSeverity.CRITICAL:
                    critical_issues.append({
                        "target": packet.target_agent_id,
                        "issue": critique.description,
                        "type": critique.issue_type.value,
                    })
        
        return {
            "total_critiques": total_critiques,
            "by_severity": dict(by_severity),
            "by_type": dict(by_type),
            "critical_issues": critical_issues,
            "agents_with_critiques": [
                p.target_agent_id for p in packets if p.critiques
            ],
        }


class SimpleArgumentLayer(ArgumentLayer):
    """
    Simplified argument layer that creates critics on-demand.
    
    Useful when you want the orchestrator to manage critic creation.
    """
    
    def __init__(
        self,
        llm: LLM,
        dimensions: Optional[list[IssueType]] = None,
        deduplicate: bool = True,
    ):
        """
        Initialize with an LLM and auto-create critics.
        
        Args:
            llm: LLM instance for critics
            dimensions: Which critique dimensions to use (all if None)
            deduplicate: Whether to deduplicate critiques
        """
        from agents.critic_agent import CriticAgent
        
        dimensions = dimensions or list(IssueType)
        
        critics = [
            CriticAgent(
                agent_id=f"critic_{dim.value}",
                llm=llm,
                focus_dimension=dim,
            )
            for dim in dimensions
        ]
        
        super().__init__(
            critics=critics,
            deduplicate=deduplicate,
        )


