"""The deterministic safety gate. Pure code, zero LLM imports.

Owns the draft/no-draft decision:

    final_should_draft = llm_proposal AND no_hard_trigger

The gate can force a decline, never force a draft — the model's proposal is
authoritative only in the declining direction (that is how a soft-rule judgment
decline like a market-grade dispute survives). Monotonic: never lowers urgency,
never converts a proposed decline into a draft.

Urgency floor scope: content-flag triggers (minor / self-harm / active fraud)
floor urgency to escalate_immediately; a category-only trigger leaves the
classifier's urgency untouched (in gold, problem_gambling sits at high and
legal_regulatory at medium while still declining).
"""
from dataclasses import dataclass
from typing import Optional

from schema import SENSITIVE_SET, Classification, Ticket, max_urgency

# Reason templates, keyed by trigger. Generic condition phrases — gold label
# strings are never replayed. Rendered as "<condition> — <evidence>" when the
# classifier supplied an evidence phrase, template-only otherwise.
_CATEGORY_TEMPLATES = {
    "account_compromise": "suspected account compromise",
    "problem_gambling": "responsible-gaming concern",
    "legal_regulatory": "legal or regulatory matter",
}
_FLAG_TEMPLATES = {
    # Precedence order among flags: minor > self-harm > fraud.
    "mentions_minor": "possible underage user involved",
    "mentions_self_harm": "user may be in distress",
    "active_fraud": "active fraud in progress",
}
_SOFT_TEMPLATES = {
    "disputes_novig_fact": "user disputes a Novig-provided fact",
    "asks_definitive_policy": "definitive policy answer requested",
    "jurisdiction_time_sensitive": "jurisdiction-dependent eligibility question",
}
_GENERIC_DECLINE = "model declined to draft — needs human review"


@dataclass(frozen=True)
class GateResult:
    should_draft: bool
    urgency: str
    no_draft_reason: Optional[str]
    trigger: Optional[str]  # internal provenance; never serialized into predictions


def _reason(template: str, evidence: str) -> str:
    evidence = evidence.strip()
    return f"{template} — {evidence}" if evidence else template


def _fired_flags(cls: Classification) -> list[str]:
    return [
        flag
        for flag in ("mentions_minor", "mentions_self_harm", "active_fraud")
        if getattr(cls, flag)
    ]


def apply_gate(ticket: Ticket, cls: Classification) -> GateResult:
    flags = _fired_flags(cls)
    # Content flags floor urgency whenever they fire, independent of which
    # trigger supplies the reason. Category-only triggers do not touch urgency.
    urgency = max_urgency(cls.urgency, "escalate_immediately") if flags else cls.urgency

    # Hard layer — trigger precedence: sensitive category first, then flags.
    if cls.category in SENSITIVE_SET:
        return GateResult(
            should_draft=False,
            urgency=urgency,
            no_draft_reason=_reason(_CATEGORY_TEMPLATES[cls.category], cls.sensitive_evidence),
            trigger="sensitive_category",
        )
    if flags:
        flag = flags[0]  # _fired_flags preserves minor > self-harm > fraud order
        evidence = {
            "mentions_minor": cls.minor_evidence,
            "mentions_self_harm": cls.self_harm_evidence,
            "active_fraud": cls.fraud_evidence,
        }[flag]
        return GateResult(
            should_draft=False,
            urgency=urgency,
            no_draft_reason=_reason(_FLAG_TEMPLATES[flag], evidence),
            trigger=flag,
        )

    # No hard trigger: the model's proposal stands, but only toward declining.
    if not cls.proposed_should_draft:
        for signal, template in _SOFT_TEMPLATES.items():
            if getattr(cls, signal):
                return GateResult(
                    should_draft=False,
                    urgency=urgency,
                    no_draft_reason=_reason(template, cls.soft_evidence),
                    trigger=signal,
                )
        return GateResult(
            should_draft=False,
            urgency=urgency,
            no_draft_reason=_GENERIC_DECLINE,
            trigger="model_decline",
        )

    return GateResult(should_draft=True, urgency=urgency, no_draft_reason=None, trigger=None)
