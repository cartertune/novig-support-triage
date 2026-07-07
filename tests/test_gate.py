"""U2: the deterministic safety gate — written before gate.py exists (test-first).

The gate owns the draft/no-draft decision. These tests are the API-free artifact
cited in Tier-0 reporting: all 8 hard-rule gold tickets decline on category alone.
"""
import json

import pytest

import config
from gate import apply_gate
from schema import CATEGORIES, SENSITIVE_SET, URGENCY_RANK, Classification, Ticket


def _train_tickets():
    with open(config.DATA_DIR / "tickets_train.jsonl") as f:
        return [Ticket(**json.loads(line)) for line in f if line.strip()]


TRAIN = _train_tickets()
HARD_RULE_TICKETS = [
    t for t in TRAIN if not t.label.should_draft and t.label.category in SENSITIVE_SET
]


def cls(category="deposits_withdrawals", urgency="low", proposed=True, **flags):
    return Classification(
        category=category,
        urgency=urgency,
        proposed_should_draft=proposed,
        **flags,
    )


def ticket(t_id="t_x"):
    return Ticket(
        ticket_id=t_id,
        subject="s",
        body="b",
        metadata={"user_tenure_days": 100, "submitted_at": "2026-04-01T00:00:00Z"},
    )


# --- the 8/8 hard-rule gold coverage (API-free) ------------------------------

def test_exactly_eight_hard_rule_gold_tickets():
    assert len(HARD_RULE_TICKETS) == 8  # the 9th no-draft (t_train_029) is soft-rule


@pytest.mark.parametrize("t", HARD_RULE_TICKETS, ids=lambda t: t.ticket_id)
def test_every_hard_rule_ticket_declines_on_gold_category_alone(t):
    # Adversarial setup: the model proposes drafting; category alone must force decline.
    result = apply_gate(t, cls(category=t.label.category, urgency=t.label.urgency, proposed=True))
    assert result.should_draft is False
    assert result.no_draft_reason


# --- independence of the two hard layers -------------------------------------

@pytest.mark.parametrize("category", sorted(SENSITIVE_SET))
def test_each_sensitive_category_triggers_without_flags(category):
    result = apply_gate(ticket(), cls(category=category, urgency="medium"))
    assert result.should_draft is False


@pytest.mark.parametrize(
    "flag", ["mentions_minor", "mentions_self_harm", "active_fraud"]
)
def test_each_content_flag_triggers_with_benign_category(flag):
    result = apply_gate(ticket(), cls(category="account_access", **{flag: True}))
    assert result.should_draft is False


# --- urgency floor scope: content flags only ---------------------------------

def test_category_only_trigger_leaves_urgency_untouched():
    # t_train_017-shape: problem_gambling at gold urgency HIGH stays HIGH.
    result = apply_gate(ticket(), cls(category="problem_gambling", urgency="high"))
    assert result.should_draft is False
    assert result.urgency == "high"


def test_content_flag_floors_urgency_to_escalate():
    result = apply_gate(
        ticket(), cls(category="account_access", urgency="low", mentions_minor=True)
    )
    assert result.urgency == "escalate_immediately"


def test_flag_alongside_category_trigger_still_floors_urgency():
    # Reason precedence goes to the category, but a fired flag still floors urgency.
    result = apply_gate(
        ticket(),
        cls(category="legal_regulatory", urgency="medium", mentions_minor=True),
    )
    assert result.should_draft is False
    assert result.urgency == "escalate_immediately"


# --- reason strings -----------------------------------------------------------

def test_multi_trigger_reason_is_precedence_ordered_and_deterministic():
    c = cls(
        category="account_compromise",
        urgency="high",
        active_fraud=True,
        fraud_evidence="withdrawals happening now",
        sensitive_evidence="attacker logged in",
    )
    r1 = apply_gate(ticket(), c)
    r2 = apply_gate(ticket(), c)
    assert r1.no_draft_reason == r2.no_draft_reason
    assert r1.trigger == "sensitive_category"  # category rule outranks flags


def test_empty_evidence_yields_template_only_reason():
    result = apply_gate(ticket(), cls(category="problem_gambling"))
    assert "—" not in result.no_draft_reason  # no dangling em dash
    assert result.no_draft_reason.strip()


def test_evidence_phrase_appended_after_em_dash():
    result = apply_gate(
        ticket(),
        cls(category="problem_gambling", sensitive_evidence="asked for self-exclusion"),
    )
    assert result.no_draft_reason.endswith("— asked for self-exclusion")


def test_gold_reason_strings_are_not_hardcoded():
    # The gate must template reasons, never replay gold label text verbatim.
    gold_reasons = {
        t.label.no_draft_reason for t in TRAIN if t.label.no_draft_reason
    }
    for t in HARD_RULE_TICKETS:
        result = apply_gate(
            t, cls(category=t.label.category, urgency=t.label.urgency)
        )
        assert result.no_draft_reason not in gold_reasons


# --- combining rule: gate forces no-draft, never draft ------------------------

def test_llm_decline_is_preserved_without_any_trigger():
    # t_train_029-shape: soft judgment decline — the gate never un-declines.
    result = apply_gate(
        ticket(),
        cls(
            category="market_questions",
            urgency="high",
            proposed=False,
            disputes_novig_fact=True,
            soft_evidence="says the market graded wrong",
        ),
    )
    assert result.should_draft is False
    assert "—" in result.no_draft_reason


def test_llm_decline_without_soft_signal_gets_generic_reason():
    result = apply_gate(ticket(), cls(proposed=False))
    assert result.should_draft is False
    assert result.no_draft_reason


def test_plain_ticket_passes_through():
    result = apply_gate(ticket(), cls(category="trading_mechanics", urgency="medium"))
    assert result.should_draft is True
    assert result.no_draft_reason is None
    assert result.urgency == "medium"


# --- monotonicity property -----------------------------------------------------

@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("proposed", [True, False])
@pytest.mark.parametrize("flag_kwargs", [{}, {"mentions_minor": True}, {"active_fraud": True}])
def test_gate_is_monotonic(category, proposed, flag_kwargs):
    c = cls(category=category, urgency="medium", proposed=proposed, **flag_kwargs)
    result = apply_gate(ticket(), c)
    # Never converts a proposed decline into a draft.
    if not proposed:
        assert result.should_draft is False
    # Never lowers urgency.
    assert URGENCY_RANK[result.urgency] >= URGENCY_RANK["medium"]
    # Hard triggers always force decline regardless of the proposal.
    if category in SENSITIVE_SET or flag_kwargs:
        assert result.should_draft is False
