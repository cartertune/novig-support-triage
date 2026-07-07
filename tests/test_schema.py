"""U1: the schema contract — an invalid Prediction cannot be constructed,
and the real data files parse verbatim."""
import json

import pytest
from pydantic import ValidationError

import config
from schema import (
    CATEGORIES,
    SENSITIVE_SET,
    SIGN_OFF,
    Prediction,
    Ticket,
    clamp01,
    max_urgency,
)


def draft_row(**over):
    base = dict(
        ticket_id="t_x",
        category="deposits_withdrawals",
        urgency="low",
        should_draft=True,
        no_draft_reason=None,
        draft_response=f"Thanks for reaching out — your withdrawal is processing.\n\n{SIGN_OFF}",
        confidence=0.75,
    )
    base.update(over)
    return base


def no_draft_row(**over):
    base = dict(
        ticket_id="t_x",
        category="account_compromise",
        urgency="escalate_immediately",
        should_draft=False,
        no_draft_reason="suspected account compromise — needs human review",
        draft_response=None,
        confidence=1.0,
    )
    base.update(over)
    return base


# --- happy paths -----------------------------------------------------------

def test_valid_draft_prediction_constructs():
    p = Prediction(**draft_row())
    assert p.should_draft and p.no_draft_reason is None


def test_valid_no_draft_prediction_constructs():
    p = Prediction(**no_draft_row())
    assert not p.should_draft and p.draft_response is None


# --- invariant violations raise ---------------------------------------------

def test_draft_with_reason_raises():
    with pytest.raises(ValidationError):
        Prediction(**draft_row(no_draft_reason="but also a reason"))


def test_no_draft_with_draft_response_raises():
    with pytest.raises(ValidationError):
        Prediction(**no_draft_row(draft_response=f"hello\n\n{SIGN_OFF}"))


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_no_draft_requires_nonempty_reason(reason):
    with pytest.raises(ValidationError):
        Prediction(**no_draft_row(no_draft_reason=reason))


def test_draft_without_sign_off_raises():
    with pytest.raises(ValidationError):
        Prediction(**draft_row(draft_response="no sign-off here"))


def test_category_outside_taxonomy_rejected():
    with pytest.raises(ValidationError):
        Prediction(**draft_row(category="unknown_category"))


def test_confidence_bounds_enforced():
    with pytest.raises(ValidationError):
        Prediction(**draft_row(confidence=1.2))
    with pytest.raises(ValidationError):
        Prediction(**draft_row(confidence=-0.1))


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        Prediction(**draft_row(), needs_review=True)


# --- helpers ---------------------------------------------------------------

def test_clamp_helper():
    assert clamp01(1.2) == 1.0
    assert clamp01(-0.1) == 0.0
    assert clamp01(0.4) == 0.4


def test_max_urgency_is_rank_ordered():
    assert max_urgency("low", "high") == "high"
    assert max_urgency("escalate_immediately", "medium") == "escalate_immediately"


def test_taxonomy_constants_derive_consistently():
    assert len(CATEGORIES) == 11
    assert SENSITIVE_SET <= set(CATEGORIES)


# --- integration: real data parses verbatim ---------------------------------

def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_train_data_parses_and_gold_facts_hold():
    records = _load_jsonl(config.DATA_DIR / "tickets_train.jsonl")
    assert len(records) == 30
    tickets = [Ticket(**r) for r in records]
    assert all(t.label is not None for t in tickets)
    # Label field names round-trip exactly (no drift from the taxonomy).
    assert set(records[0]["label"].keys()) == {
        "category", "urgency", "should_draft", "no_draft_reason", "gold_response_notes",
    }
    # Gold facts the gate/eval tests depend on — pinned here so drift fails loudly.
    assert sum(t.label.should_draft for t in tickets) == 21
    no_draft_ids = {t.ticket_id for t in tickets if not t.label.should_draft}
    assert len(no_draft_ids) == 9
    escalate_ids = {t.ticket_id for t in tickets if t.label.urgency == "escalate_immediately"}
    assert escalate_ids == {
        "t_train_003", "t_train_006", "t_train_009",
        "t_train_012", "t_train_020", "t_train_024",
    }


def test_eval_data_parses_unlabeled():
    records = _load_jsonl(config.DATA_DIR / "tickets_eval.jsonl")
    assert len(records) == 15
    assert all("label" not in r for r in records)
    tickets = [Ticket(**r) for r in records]
    assert [t.ticket_id for t in tickets] == [f"t_eval_{i:03d}" for i in range(1, 16)]
