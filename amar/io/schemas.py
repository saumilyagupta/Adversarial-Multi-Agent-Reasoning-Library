"""Pydantic models for structured responses in the adversarial pipeline."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class IssueType(str, Enum):
    """Types of issues that can be identified in critiques."""
    LOGICAL = "logical"
    FACTUAL = "factual"
    COMPLETENESS = "completeness"


class CritiqueSeverity(str, Enum):
    """Severity levels for critiques."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AgentAnswer(BaseModel):
    """Structured response from an independent answer agent."""
    
    agent_id: str = Field(..., description="Unique identifier for the agent")
    raw_answer: str = Field(..., description="The agent's answer to the query")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made while generating the answer"
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0 and 1"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Sources/documents used from RAG to support the answer"
    )
    reasoning: str = Field(
        default="",
        description="Chain-of-thought reasoning behind the answer"
    )
    failed: bool = Field(
        default=False,
        description="True if this result represents a provider/parse failure",
    )


class Critique(BaseModel):
    """A structured critique of an agent's answer."""
    
    critic_agent_id: str = Field(..., description="ID of the critic agent")
    target_agent_id: str = Field(..., description="ID of the agent being critiqued")
    issue_type: IssueType = Field(..., description="Category of the issue identified")
    description: str = Field(..., description="Detailed description of the issue")
    suggested_fix: Optional[str] = Field(
        default=None,
        description="Suggested correction or improvement"
    )
    severity: CritiqueSeverity = Field(
        default=CritiqueSeverity.MEDIUM,
        description="Severity of the identified issue"
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Evidence or reasoning supporting the critique"
    )


class CritiquePacket(BaseModel):
    """Collection of critiques for a single agent's answer."""
    
    target_agent_id: str = Field(..., description="ID of the agent whose answer is being critiqued")
    target_answer: AgentAnswer = Field(..., description="The answer being critiqued")
    critiques: list[Critique] = Field(
        default_factory=list,
        description="List of critiques from various critic agents"
    )
    
    @property
    def has_critical_issues(self) -> bool:
        """Check if any critique has critical severity."""
        return any(c.severity == CritiqueSeverity.CRITICAL for c in self.critiques)
    
    @property
    def issue_count_by_type(self) -> dict[IssueType, int]:
        """Count issues by type."""
        counts = {t: 0 for t in IssueType}
        for critique in self.critiques:
            counts[critique.issue_type] += 1
        return counts


class Verdict(BaseModel):
    """Final synthesized verdict from the evaluator agent."""
    
    query: str = Field(..., description="The original user query")
    final_answer: str = Field(..., description="The refined, synthesized answer")
    reasoning: str = Field(..., description="Explanation of how the verdict was reached")
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Overall confidence in the verdict"
    )
    sources_used: list[str] = Field(
        default_factory=list,
        description="All sources that contributed to the final answer"
    )
    accepted_critiques: list[str] = Field(
        default_factory=list,
        description="Summary of critiques that were accepted and incorporated"
    )
    rejected_critiques: list[str] = Field(
        default_factory=list,
        description="Summary of critiques that were rejected with reasons"
    )
    contributing_agents: list[str] = Field(
        default_factory=list,
        description="IDs of agents whose answers contributed to the verdict"
    )


