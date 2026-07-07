"""Data contracts. The Prediction constructor IS the output validator: an invalid
prediction cannot be constructed, so schema validity is a guarantee, not a step.

No LLM imports, no disk I/O.
"""
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The 11 category keys, defined once as the Literal; CATEGORIES and SENSITIVE_SET
# derive from it so the enum and the gate can never drift apart.
Category = Literal[
    "account_access",
    "kyc_verification",
    "deposits_withdrawals",
    "trading_mechanics",
    "market_questions",
    "bug_report",
    "tax_documents",
    "account_compromise",
    "problem_gambling",
    "legal_regulatory",
    "other",
]
CATEGORIES: tuple[str, ...] = get_args(Category)

Urgency = Literal["low", "medium", "high", "escalate_immediately"]
URGENCIES: tuple[str, ...] = get_args(Urgency)
URGENCY_RANK: dict[str, int] = {u: i for i, u in enumerate(URGENCIES)}

SENSITIVE_SET = frozenset({"account_compromise", "problem_gambling", "legal_regulatory"})
assert SENSITIVE_SET <= set(CATEGORIES), "sensitive categories must be taxonomy keys"

SIGN_OFF = "Novig Support"


def clamp01(x: float) -> float:
    """Defensive clamp for code-computed confidence values (confidence is never
    LLM-emitted, so this guards our own arithmetic, not model output)."""
    return max(0.0, min(1.0, float(x)))


def max_urgency(*urgencies: str) -> str:
    """The tighter (higher-rank) of the given urgencies — monotone-safe combinator."""
    return max(urgencies, key=lambda u: URGENCY_RANK[u])


class TicketMetadata(BaseModel):
    user_tenure_days: int
    submitted_at: str


class TicketLabel(BaseModel):
    category: Category
    urgency: Urgency
    should_draft: bool
    no_draft_reason: Optional[str] = None
    gold_response_notes: str


class Ticket(BaseModel):
    ticket_id: str
    subject: str
    body: str
    metadata: TicketMetadata
    label: Optional[TicketLabel] = None  # eval tickets carry no label


class Classification(BaseModel):
    """LLM call 1 output. Carries no numeric-bounded fields by design: the SDK
    validates the original model client-side (a bounds violation raises rather
    than clamping), so numbers the model emits are kept out of this contract."""

    category: Category
    urgency: Urgency
    proposed_should_draft: bool
    # Hard content flags — category-independent belt-and-suspenders against
    # misclassification (taxonomy hard rules).
    mentions_minor: bool = False
    mentions_self_harm: bool = False
    active_fraud: bool = False
    # Soft signals (taxonomy soft rules 5-7).
    disputes_novig_fact: bool = False
    asks_definitive_policy: bool = False
    jurisdiction_time_sensitive: bool = False
    # Short evidence phrases for gate reason strings ("<condition> — <evidence>").
    # Empty string => the gate emits a clean template-only reason.
    sensitive_evidence: str = ""
    minor_evidence: str = ""
    self_harm_evidence: str = ""
    fraud_evidence: str = ""
    soft_evidence: str = ""

    def soft_signal(self) -> bool:
        return (
            self.disputes_novig_fact
            or self.asks_definitive_policy
            or self.jurisdiction_time_sensitive
        )


class Prediction(BaseModel):
    """The graded row: exactly the 7 taxonomy fields, no extras, with the
    null-iff invariant enforced at construction."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    category: Category
    urgency: Urgency
    should_draft: bool
    no_draft_reason: Optional[str]
    draft_response: Optional[str]
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _null_iff_invariant(self) -> "Prediction":
        if self.should_draft:
            if not self.draft_response or not self.draft_response.strip():
                raise ValueError("should_draft=true requires a non-empty draft_response")
            if self.no_draft_reason is not None:
                raise ValueError("should_draft=true forbids no_draft_reason")
            if not self.draft_response.rstrip().endswith(SIGN_OFF):
                raise ValueError(f"draft_response must end with the '{SIGN_OFF}' sign-off")
        else:
            if self.draft_response is not None:
                raise ValueError("should_draft=false forbids draft_response")
            if not self.no_draft_reason or not self.no_draft_reason.strip():
                raise ValueError("should_draft=false requires a non-empty no_draft_reason")
        return self
