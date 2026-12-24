"""Pydantic models used by the pipeline.

Results (AgentAnswer, Critique, ...) are owned by the library. Drafts are what a
model is asked to write. Keeping them apart means model output can never set
library fields such as `failed`, `agent_id` or `sources`.
"""

from enum import Enum
from typing import Annotated, Any, Optional

from pydantic import AliasChoices, BaseModel, BeforeValidator, Field, StringConstraints

# ---- lenient field types for model-written values ----------------------------


def _fold_case(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _to_fraction(value: Any) -> Any:
    """Accept 0.85, "0.85", 85 and "85%". Values such as 1.5 stay invalid."""
    is_percent = isinstance(value, str) and value.strip().endswith("%")
    try:
        number = float(value.strip().rstrip("%")) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return value
    return number / 100 if is_percent or number >= 2 else number


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Confidence = Annotated[float, BeforeValidator(_to_fraction), Field(ge=0.0, le=1.0)]


class IssueType(str, Enum):
    LOGICAL = "logical"
    FACTUAL = "factual"
    COMPLETENESS = "completeness"


class CritiqueSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ResponseDecision(str, Enum):
    """What an author did with a critique of their answer."""

    ACCEPT = "accept"
    REBUT = "rebut"
    NO_RESPONSE = "no_response"


class RulingDecision(str, Enum):
    """What the judge decided about a critique."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNRESOLVED = "unresolved"


# ---- drafts: what models write -----------------------------------------------


class AnswerDraft(BaseModel):
    raw_answer: Text = Field(validation_alias=AliasChoices("raw_answer", "answer"))
    reasoning: str = ""
    assumptions: list[str] = Field(default_factory=list)
    confidence: Confidence = 0.5


class IssueDraft(BaseModel):
    issue_type: Annotated[IssueType, BeforeValidator(_fold_case)]
    severity: Annotated[CritiqueSeverity, BeforeValidator(_fold_case)] = CritiqueSeverity.MEDIUM
    description: Text
    quote: Optional[str] = None
    suggested_fix: Optional[str] = None


class CritiqueDraft(BaseModel):
    # Required, so that an unrelated object is not read as "no issues".
    issues: list[IssueDraft]


class ResponseDraft(BaseModel):
    critique_id: str
    decision: Annotated[ResponseDecision, BeforeValidator(_fold_case)]
    reason: str = ""


class RevisionDraft(BaseModel):
    responses: list[ResponseDraft]
    revised_answer: Optional[AnswerDraft] = None


class RulingDraft(BaseModel):
    critique_id: str
    decision: Annotated[RulingDecision, BeforeValidator(_fold_case)]
    reason: str = ""


class VerdictDraft(BaseModel):
    final_answer: Text
    reasoning: str = ""
    confidence: Optional[Confidence] = None
    rulings: list[RulingDraft] = Field(default_factory=list)
    contributing_answers: list[int] = Field(default_factory=list)


# ---- results: what the library returns ---------------------------------------


class AgentAnswer(BaseModel):
    """One agent's answer. When `failed` is true, `raw_answer` holds the
    unparseable output or the error, and must not be used as an answer."""

    agent_id: str
    raw_answer: str
    assumptions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    reasoning: str = ""
    failed: bool = False


class Critique(BaseModel):
    """One issue raised by a critic.

    `quote_verified` is True or False when the critic quoted the answer, and
    None when it gave no quote (normal for something missing).
    """

    id: str = ""
    critic_agent_id: str
    target_agent_id: str
    issue_type: IssueType
    severity: CritiqueSeverity = CritiqueSeverity.MEDIUM
    description: str
    quote: Optional[str] = None
    quote_verified: Optional[bool] = None
    suggested_fix: Optional[str] = None


class CritiqueReport(BaseModel):
    """One critic's review of one answer. No critiques and `failed=False`
    means the critic found no issues."""

    critic_agent_id: str
    target_agent_id: str
    critiques: list[Critique] = Field(default_factory=list)
    failed: bool = False
    error: Optional[str] = None


class CritiqueResponse(BaseModel):
    critique_id: str
    decision: ResponseDecision
    reason: str = ""


class Revision(BaseModel):
    """An author's reply to the critiques of their answer. `answer` is the
    answer after the reply, which is the original unless `changed` is true."""

    agent_id: str
    answer: AgentAnswer
    changed: bool = False
    responses: list[CritiqueResponse] = Field(default_factory=list)
    failed: bool = False
    error: Optional[str] = None


class Ruling(BaseModel):
    critique_id: str
    decision: RulingDecision
    reason: str = ""


class Verdict(BaseModel):
    """The judge's decision. There is one ruling per critique, always."""

    query: str
    final_answer: str = ""
    reasoning: str = ""
    confidence: Optional[float] = None
    rulings: list[Ruling] = Field(default_factory=list)
    contributing_agents: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    failed: bool = False
    error: Optional[str] = None
