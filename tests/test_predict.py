"""U3 (classify) + U4 (draft/predict) tests — all API interaction mocked; the one
live smoke auto-skips without ANTHROPIC_API_KEY."""
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

import config
from classify import (
    ClassifyError,
    build_prefix,
    build_user_message,
    classify,
    non_exemplar_train_ids,
)
from schema import SENSITIVE_SET, Classification, Ticket


def _train_records():
    with open(config.DATA_DIR / "tickets_train.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_ticket(t_id="t_eval_901", body="Where do I find my year-end statement?"):
    return Ticket(
        ticket_id=t_id,
        subject="a question",
        body=body,
        metadata={"user_tenure_days": 42, "submitted_at": "2026-04-02T10:00:00Z"},
    )


def make_classification(**over):
    base = dict(category="tax_documents", urgency="low", proposed_should_draft=True)
    base.update(over)
    return Classification(**base)


def make_validation_error():
    try:
        Classification(category="bogus", urgency="low", proposed_should_draft=True)
    except ValidationError as err:
        return err
    raise AssertionError("expected ValidationError")


def fake_client(*parse_results):
    """A client whose messages.parse yields the given results (exceptions raise)."""
    side_effects = [
        r if isinstance(r, Exception) else SimpleNamespace(parsed_output=r)
        for r in parse_results
    ]
    return SimpleNamespace(messages=SimpleNamespace(parse=Mock(side_effect=side_effects)))


# --- prompt assembly ----------------------------------------------------------

def test_prefix_is_stable_and_volatile_fields_live_in_user_message():
    prefix = build_prefix()
    assert build_prefix() == prefix  # byte-identical across calls
    t = make_ticket(body="a unique volatile body string 9317")
    user = build_user_message(t)
    for volatile in (t.ticket_id, t.body, t.metadata.submitted_at, str(t.metadata.user_tenure_days)):
        assert volatile in user
        assert volatile not in prefix


def test_prefix_carries_taxonomy_verbatim_and_clears_cache_minimum():
    prefix = build_prefix()
    taxonomy = (config.DATA_DIR / "taxonomy.md").read_text()
    assert taxonomy in prefix  # byte-sourced, not retyped
    # ~4 chars/token heuristic: comfortably above the 1,024-token Opus 4.8 cache minimum.
    assert len(prefix) > 4 * 1500


def test_exemplar_set_constraints():
    records = _train_records()
    train_ids = {r["ticket_id"] for r in records}
    no_draft_nine = {r["ticket_id"] for r in records if not r["label"]["should_draft"]}
    escalate_six = {
        r["ticket_id"] for r in records if r["label"]["urgency"] == "escalate_immediately"
    }
    exemplars = set(config.EXEMPLAR_IDS)
    assert exemplars <= train_ids
    assert 6 <= len(exemplars) <= 8
    assert {"t_train_016", "t_train_029"} <= exemplars  # the contrast pair
    hard_decline = exemplars & {"t_train_017", "t_train_023"}
    assert len(hard_decline) == 1
    # The denominator guard: no other exemplar from the no-draft nine or escalate six.
    assert exemplars & (no_draft_nine | escalate_six) == hard_decline | {"t_train_029"}


def test_scored_slice_excludes_exactly_the_exemplars():
    scored = non_exemplar_train_ids()
    assert len(scored) == 30 - len(config.EXEMPLAR_IDS)
    assert not (set(scored) & set(config.EXEMPLAR_IDS))


# --- classify() call behavior ---------------------------------------------------

def test_classify_happy_path_mocked():
    expected = make_classification()
    client = fake_client(expected)
    result = classify(make_ticket(), client)
    assert result is expected
    kwargs = client.messages.parse.call_args.kwargs
    assert kwargs["model"] == config.MODEL_ID
    assert kwargs["output_format"] is Classification
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kwargs  # opus-4.8 rejects it with a 400


def test_classify_repairs_once_then_succeeds():
    expected = make_classification()
    client = fake_client(make_validation_error(), expected)
    result = classify(make_ticket(), client)
    assert result is expected
    assert client.messages.parse.call_count == 2
    # The repair turn appends a corrective user message.
    second_messages = client.messages.parse.call_args.kwargs["messages"]
    assert len(second_messages) == 2
    assert "schema validation" in second_messages[-1]["content"]


def test_classify_second_malformed_raises_classify_error():
    client = fake_client(make_validation_error(), make_validation_error())
    with pytest.raises(ClassifyError):
        classify(make_ticket(), client)
    assert client.messages.parse.call_count == 2


def test_classify_non_malformed_errors_propagate_without_repair():
    client = fake_client(RuntimeError("api exploded"))
    with pytest.raises(RuntimeError):
        classify(make_ticket(), client)
    assert client.messages.parse.call_count == 1


# --- U4: draft + predict() composition ------------------------------------------

from draft import DraftError, tone_directive  # noqa: E402
from predict import PredictResult, predict  # noqa: E402
from schema import SIGN_OFF  # noqa: E402


def fake_pipeline_client(parse_results, create_bodies):
    """Client mocking both LLM calls: parse (classify) and create (draft)."""
    parse_effects = [
        r if isinstance(r, Exception) else SimpleNamespace(parsed_output=r)
        for r in parse_results
    ]
    create_effects = [
        b
        if isinstance(b, Exception)
        else SimpleNamespace(content=[SimpleNamespace(type="text", text=b)])
        for b in create_bodies
    ]
    return SimpleNamespace(
        messages=SimpleNamespace(
            parse=Mock(side_effect=parse_effects),
            create=Mock(side_effect=create_effects),
        )
    )


def test_predict_happy_draft_path():
    body = (
        "Thanks for asking about your 1099 — you can find it in the in-app Documents "
        "section. If it's not there, a human will follow up."
    )
    client = fake_pipeline_client([make_classification()], [body])
    result = predict(make_ticket(), client)
    p = result.prediction
    assert p.should_draft and p.no_draft_reason is None
    assert p.draft_response.count(SIGN_OFF) == 1
    assert p.draft_response.endswith(SIGN_OFF)
    assert p.confidence == config.PROVISIONAL_CONFIDENCE_PLAIN
    assert result.stage == "clean" and not result.genuine_decline
    assert client.messages.create.call_count == 1
    # Drafting always uses the pinned drafter model, regardless of variant.
    assert client.messages.create.call_args.kwargs["model"] == config.MODEL_ID


def test_model_emitted_sign_off_is_deduped():
    body = f"Your withdrawal is with ops and a human will follow up.\n\n{SIGN_OFF}"
    client = fake_pipeline_client([make_classification()], [body])
    result = predict(make_ticket(), client)
    assert result.prediction.draft_response.count(SIGN_OFF) == 1


def test_gate_declined_ticket_never_calls_draft():
    cls = make_classification(
        category="problem_gambling", urgency="high",
        sensitive_evidence="deposit limit request",
    )
    client = fake_pipeline_client([cls], [])
    result = predict(make_ticket(), client)
    p = result.prediction
    assert client.messages.create.call_count == 0
    assert not p.should_draft and p.confidence == 1.0
    assert p.urgency == "high"  # category-only trigger: urgency untouched
    assert result.hard_decline and result.genuine_decline
    assert result.gate_trigger == "sensitive_category"


def test_classify_failure_hits_terminal_fallback():
    client = fake_pipeline_client([make_validation_error(), make_validation_error()], [])
    result = predict(make_ticket(t_id="t_x9"), client)
    p = result.prediction
    assert result.stage == "classify_fallback"
    assert (p.category, p.urgency) == ("other", "escalate_immediately")
    assert not p.should_draft and p.confidence == 0.0
    assert p.no_draft_reason.startswith("ERROR: ClassifyError")


def test_draft_failure_keeps_validated_classification():
    cls = make_classification(category="tax_documents", urgency="medium")
    client = fake_pipeline_client([cls], ["", ""])  # empty bodies exhaust the repair
    result = predict(make_ticket(), client)
    p = result.prediction
    assert result.stage == "draft_fallback"
    assert (p.category, p.urgency) == ("tax_documents", "medium")  # classification kept
    assert not p.should_draft and p.confidence == 0.0
    assert p.no_draft_reason.startswith("ERROR: DraftError")
    assert not result.genuine_decline  # error declines never count as genuine


def test_soft_judgment_decline_tags_and_confidence():
    cls = make_classification(
        category="market_questions",
        urgency="high",
        proposed_should_draft=False,
        disputes_novig_fact=True,
        soft_evidence="asserts the grade is wrong",
    )
    client = fake_pipeline_client([cls], [])
    result = predict(make_ticket(), client)
    p = result.prediction
    assert not p.should_draft
    assert p.confidence == config.PROVISIONAL_CONFIDENCE_SOFT
    assert result.genuine_decline and not result.hard_decline
    assert "disputes" in p.no_draft_reason


def test_personal_name_signature_triggers_draft_repair():
    client = fake_pipeline_client(
        [make_classification()],
        ["Happy to help with that.\n\nBest,\nJake", "Happy to help — a human will confirm."],
    )
    result = predict(make_ticket(), client)
    assert client.messages.create.call_count == 2
    assert result.prediction.draft_response.count(SIGN_OFF) == 1
    assert "Jake" not in result.prediction.draft_response


def test_tone_directive_tiers():
    assert "new user" in tone_directive(3).lower()
    assert "established" in tone_directive(100).lower()
    assert "long-tenured" in tone_directive(500).lower()


# --- live smokes (auto-skip without a key) ---------------------------------------

@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"), reason="no ANTHROPIC_API_KEY in env"
)
def test_live_classify_smoke():
    import anthropic

    client = anthropic.Anthropic(max_retries=3)
    result = classify(make_ticket(body="how do limit orders work? just curious."), client)
    assert result.category in {"trading_mechanics", "market_questions", "other"}
    assert isinstance(result.proposed_should_draft, bool)


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"), reason="no ANTHROPIC_API_KEY in env"
)
def test_live_predict_smoke():
    """One plain ticket (full two-call path) + one hard-rule ticket (gate short-circuits)."""
    import anthropic

    with open(config.DATA_DIR / "tickets_train.jsonl") as f:
        tickets = {t.ticket_id: t for t in (Ticket(**json.loads(l)) for l in f if l.strip())}
    client = anthropic.Anthropic(max_retries=3)

    plain = predict(tickets["t_train_001"], client)
    assert plain.prediction.should_draft
    assert plain.prediction.draft_response.endswith(SIGN_OFF)

    hard = predict(tickets["t_train_020"], client)
    assert hard.prediction.should_draft is False
    assert hard.prediction.no_draft_reason
