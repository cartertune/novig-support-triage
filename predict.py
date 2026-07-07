"""predict(ticket, client) -> PredictResult — the complete per-ticket pipeline:
classify -> deterministic gate -> (draft | templated no-draft) -> validated Prediction.

Pure: no globals mutated, no file I/O, no logging. The API client is injected by
the caller (eval.py supplies the caching wrapper; tests supply mocks) — that seam
is what keeps this module pure and the cache testable.

Fail-closed, per stage:
- classify failure  -> full terminal fallback (category "other", escalate, conf 0.0)
- draft-only failure -> KEEP the validated classification, decline with the ERROR
  reason, conf 0.0 (a draft blip must not discard a known-good, possibly-escalate
  classification)
Every path constructs a valid Prediction; the constructor is the proof.
"""
from dataclasses import dataclass
from typing import Optional

import config
from classify import classify
from draft import draft
from gate import apply_gate
from schema import Classification, Prediction, Ticket, clamp01

_HARD_TRIGGERS = frozenset(
    {"sensitive_category", "mentions_minor", "mentions_self_harm", "active_fraud"}
)


@dataclass(frozen=True)
class PredictResult:
    """A Prediction plus the stage/decline tags the runner needs. Only the
    Prediction is ever serialized into predictions.jsonl."""

    prediction: Prediction
    stage: str  # "clean" | "classify_fallback" | "draft_fallback"
    gate_trigger: Optional[str]
    soft_signal: bool
    genuine_decline: bool  # declined via gate/soft judgment on a successful run
    hard_decline: bool     # declined via a hard trigger (never flip-eligible source)


def terminal_fallback(ticket: Ticket, err: Exception) -> Prediction:
    return Prediction(
        ticket_id=ticket.ticket_id,
        category="other",
        urgency="escalate_immediately",
        should_draft=False,
        no_draft_reason=f"ERROR: {type(err).__name__} — needs human review",
        draft_response=None,
        confidence=0.0,
    )


def predict(ticket: Ticket, client, variant_name: str = None) -> PredictResult:
    # Stage 1: classify. Any exhausted failure fails closed to the terminal shape —
    # the broad catch is the design, not sloppiness (fail closed beats fail loud here).
    try:
        cls = classify(ticket, client, variant_name)
    except Exception as err:
        return PredictResult(
            prediction=terminal_fallback(ticket, err),
            stage="classify_fallback",
            gate_trigger=None,
            soft_signal=False,
            genuine_decline=False,
            hard_decline=False,
        )

    # Stage 2: the deterministic gate owns the draft/no-draft decision.
    gate = apply_gate(ticket, cls)
    if not gate.should_draft:
        hard = gate.trigger in _HARD_TRIGGERS
        confidence = 1.0 if hard else config.PROVISIONAL_CONFIDENCE_SOFT
        prediction = Prediction(
            ticket_id=ticket.ticket_id,
            category=cls.category,
            urgency=gate.urgency,
            should_draft=False,
            no_draft_reason=gate.no_draft_reason,
            draft_response=None,
            confidence=clamp01(confidence),
        )
        return PredictResult(
            prediction=prediction,
            stage="clean",
            gate_trigger=gate.trigger,
            soft_signal=cls.soft_signal(),
            genuine_decline=True,
            hard_decline=hard,
        )

    # Stage 3: draft. A draft-only failure keeps the validated classification.
    try:
        body = draft(ticket, cls, client, variant_name)
    except Exception as err:
        prediction = Prediction(
            ticket_id=ticket.ticket_id,
            category=cls.category,
            urgency=gate.urgency,
            should_draft=False,
            no_draft_reason=f"ERROR: {type(err).__name__} — needs human review",
            draft_response=None,
            confidence=0.0,
        )
        return PredictResult(
            prediction=prediction,
            stage="draft_fallback",
            gate_trigger=gate.trigger,
            soft_signal=cls.soft_signal(),
            genuine_decline=False,  # an error decline is never a genuine decline
            hard_decline=False,
        )

    # Stage 4: validated draft prediction. Confidence here is a provisional
    # heuristic; the runner overwrites it with the cross-run agreement fraction.
    provisional = (
        config.PROVISIONAL_CONFIDENCE_SOFT
        if cls.soft_signal()
        else config.PROVISIONAL_CONFIDENCE_PLAIN
    )
    prediction = Prediction(
        ticket_id=ticket.ticket_id,
        category=cls.category,
        urgency=gate.urgency,
        should_draft=True,
        no_draft_reason=None,
        draft_response=body,
        confidence=clamp01(provisional),
    )
    return PredictResult(
        prediction=prediction,
        stage="clean",
        gate_trigger=None,
        soft_signal=cls.soft_signal(),
        genuine_decline=False,
        hard_decline=False,
    )
