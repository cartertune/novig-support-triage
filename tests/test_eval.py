"""U5: runner semantics (canonical, error rows, stability flip, agreement),
cache behavior, tiered metrics with hand-checked values, compare mode, artifacts.
Everything mocked — no API key needed."""
import json
import re
from types import SimpleNamespace

import pytest

import config
from classify import non_exemplar_train_ids
from eval import (
    FLIP_REASON,
    CachingClient,
    Tally,
    aggregate_runs,
    compare_runs,
    compute_metrics,
    label_free_report,
    load_tickets,
    render_report,
    run_split,
    run_ticket,
    write_predictions,
)
from predict import PredictResult
from schema import Classification, Prediction, Ticket


# --- synthetic builders --------------------------------------------------------

def ticket(t_id="t_x"):
    return Ticket(
        ticket_id=t_id, subject="s", body="b",
        metadata={"user_tenure_days": 50, "submitted_at": "2026-04-01T00:00:00Z"},
    )


def draft_pred(t_id="t_x", category="tax_documents", urgency="low", confidence=0.75):
    return Prediction(
        ticket_id=t_id, category=category, urgency=urgency, should_draft=True,
        no_draft_reason=None, draft_response="All set — a human will confirm.\n\nNovig Support",
        confidence=confidence,
    )


def decline_pred(t_id="t_x", category="tax_documents", urgency="high",
                 reason="responsible-gaming concern", confidence=1.0):
    return Prediction(
        ticket_id=t_id, category=category, urgency=urgency, should_draft=False,
        no_draft_reason=reason, draft_response=None, confidence=confidence,
    )


def rr(prediction, stage="clean", genuine=False, hard=False, soft=False):
    return PredictResult(
        prediction=prediction, stage=stage, gate_trigger=None,
        soft_signal=soft, genuine_decline=genuine, hard_decline=hard,
    )


# --- canonical selection and error rows ------------------------------------------

def test_canonical_skips_classify_errored_run():
    runs = [
        rr(decline_pred(reason="ERROR: ClassifyError — needs human review",
                        category="other", urgency="escalate_immediately", confidence=0.0),
           stage="classify_fallback"),
        rr(draft_pred()),
    ]
    out = aggregate_runs(ticket(), runs)
    assert not out.error_row
    assert out.final.should_draft  # canonical = run 2
    assert out.agreement == 1.0    # over the 1 successful run


def test_canonical_prefers_clean_over_draft_fallback():
    runs = [
        rr(decline_pred(reason="ERROR: DraftError — needs human review", confidence=0.0),
           stage="draft_fallback"),
        rr(draft_pred()),
    ]
    out = aggregate_runs(ticket(), runs)
    assert out.final.should_draft  # the clean run wins canonical
    assert not out.draft_fallback


def test_all_runs_classify_errored_is_an_error_row():
    fallback = decline_pred(
        reason="ERROR: ClassifyError — needs human review",
        category="other", urgency="escalate_immediately", confidence=0.0,
    )
    runs = [rr(fallback, stage="classify_fallback")] * 5
    out = aggregate_runs(ticket(), runs)
    assert out.error_row and out.needs_review
    assert out.final.no_draft_reason.startswith("ERROR:")  # still emitted, never dropped


def test_draft_fallback_canonical_keeps_classification_and_is_footnoted():
    runs = [rr(decline_pred(category="kyc_verification", urgency="medium",
                            reason="ERROR: DraftError — needs human review", confidence=0.0),
               stage="draft_fallback")]
    out = aggregate_runs(ticket(), runs)
    assert out.draft_fallback and out.needs_review
    assert out.final.category == "kyc_verification"  # scored for category/urgency


# --- stability flip ---------------------------------------------------------------

def test_flip_fires_on_hard_gate_decliner_and_takes_max_urgency():
    # The 2-of-5-say-sensitive scenario: canonical drafts, two runs hard-decline.
    runs = [
        rr(draft_pred(urgency="low")),
        rr(decline_pred(urgency="escalate_immediately"), genuine=True, hard=True),
        rr(draft_pred(urgency="low")),
        rr(decline_pred(urgency="escalate_immediately"), genuine=True, hard=True),
        rr(draft_pred(urgency="low")),
    ]
    out = aggregate_runs(ticket(), runs)
    assert out.flipped and out.needs_review
    assert out.final.should_draft is False
    assert out.final.no_draft_reason == FLIP_REASON
    assert out.final.urgency == "escalate_immediately"  # max over canonical + decliners
    assert out.final.confidence == min(3 / 5, config.FLIP_CONFIDENCE_CAP)


def test_flip_does_not_fire_on_error_fallback_decliner():
    runs = [
        rr(draft_pred()),
        rr(decline_pred(reason="ERROR: DraftError — needs human review", confidence=0.0),
           stage="draft_fallback"),  # an error decline, not a genuine one
    ]
    out = aggregate_runs(ticket(), runs)
    assert not out.flipped
    assert out.final.should_draft  # a network blip never flips a good draft


def test_flip_never_goes_no_draft_to_draft():
    runs = [
        rr(decline_pred(confidence=0.5), genuine=True, soft=True),  # canonical declined
        rr(draft_pred()),
        rr(draft_pred()),
    ]
    out = aggregate_runs(ticket(), runs)
    assert out.final.should_draft is False
    assert not out.flipped


def test_hard_decline_canonical_confidence_stays_fixed():
    runs = [
        rr(decline_pred(confidence=1.0), genuine=True, hard=True),
        rr(draft_pred()),
    ]
    out = aggregate_runs(ticket(), runs)
    assert out.final.confidence == 1.0  # deterministic hard path, never thresholded


def test_clean_draft_confidence_equals_agreement():
    runs = [rr(draft_pred()), rr(draft_pred()), rr(decline_pred(confidence=0.5),
               stage="draft_fallback")]  # error decline: excluded from flip, in agreement denom
    out = aggregate_runs(ticket(), runs)
    assert out.final.should_draft
    assert out.final.confidence == pytest.approx(2 / 3)  # runner overwrote the 0.75 heuristic


def test_flipped_row_serializes_to_exactly_seven_fields():
    runs = [rr(draft_pred()), rr(decline_pred(), genuine=True, hard=True)]
    out = aggregate_runs(ticket(), runs)
    row = json.loads(out.final.model_dump_json())
    assert set(row) == {
        "ticket_id", "category", "urgency", "should_draft",
        "no_draft_reason", "draft_response", "confidence",
    }
    assert "needs_review" not in row  # lives in run_metadata.json only


# --- caching client ---------------------------------------------------------------

def mock_inner(cls=None, body="Happy to help — a human will confirm."):
    cls = cls or Classification(
        category="tax_documents", urgency="low", proposed_should_draft=True
    )
    usage = SimpleNamespace(input_tokens=100, output_tokens=50)

    def parse(**kwargs):
        return SimpleNamespace(parsed_output=cls, usage=usage)

    def create(**kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=body)], usage=usage
        )

    inner = SimpleNamespace()
    inner.messages = SimpleNamespace()
    inner.messages.parse = SimpleNamespace(side_effect=None)
    # Wrap with counters:
    calls = {"parse": 0, "create": 0}

    def counted_parse(**kwargs):
        calls["parse"] += 1
        return parse(**kwargs)

    def counted_create(**kwargs):
        calls["create"] += 1
        return create(**kwargs)

    inner.messages.parse = counted_parse
    inner.messages.create = counted_create
    inner.calls = calls
    return inner


def test_cache_distinct_per_run_idx_and_stage_then_full_replay(tmp_path):
    inner = mock_inner()
    tally = Tally()
    t = ticket("t_c1")
    out1 = run_ticket(t, inner, "v1", n_runs=2, tally=tally, cache_dir=tmp_path)
    assert inner.calls["parse"] == 2  # run_idx in the key: each run is a real sample
    assert inner.calls["create"] == 2
    files = {p.name for p in tmp_path.iterdir()}
    assert len(files) == 4  # 2 runs x (classify + draft): stage in the key
    assert any("__classify__" in f for f in files)
    assert any("__draft__" in f for f in files)
    # Re-invocation: zero new API calls — the cache is the resume mechanism.
    out2 = run_ticket(t, inner, "v1", n_runs=2, tally=tally, cache_dir=tmp_path)
    assert inner.calls["parse"] == 2 and inner.calls["create"] == 2
    assert out2.final == out1.final


def test_cache_busts_on_prompt_or_upstream_classification_change(tmp_path):
    tally = Tally()
    client = CachingClient(mock_inner(), "t_c2", 0, tally, effort=None, cache_dir=tmp_path)
    base = dict(model=config.MODEL_ID, max_tokens=10,
                system=[{"type": "text", "text": "PREFIX A"}],
                messages=[{"role": "user", "content": "same ticket"}])
    client.create(**base)
    # Prompt-assembly edit (no version bump anywhere) -> distinct entry.
    client.create(**{**base, "system": [{"type": "text", "text": "PREFIX B"}]})
    # Upstream classification change lands in the draft user message -> distinct entry.
    client.create(**{**base, "messages": [{"role": "user", "content": "category changed"}]})
    assert len(list(tmp_path.iterdir())) == 3


def test_cache_key_includes_effort(tmp_path):
    tally = Tally()
    kwargs = dict(model=config.MODEL_ID, max_tokens=10,
                  system=[{"type": "text", "text": "P"}],
                  messages=[{"role": "user", "content": "t"}])
    CachingClient(mock_inner(), "t_c3", 0, tally, effort=None, cache_dir=tmp_path).create(**kwargs)
    CachingClient(mock_inner(), "t_c3", 0, tally, effort="low", cache_dir=tmp_path).create(**kwargs)
    assert len(list(tmp_path.iterdir())) == 2  # an effort probe never replays default-tier responses


# --- metrics with hand-checked values ---------------------------------------------

def _gold(category, urgency, should_draft):
    return SimpleNamespace(category=category, urgency=urgency, should_draft=should_draft)


def test_metrics_hand_checked():
    gold = {
        "a": _gold("tax_documents", "low", True),
        "b": _gold("account_compromise", "escalate_immediately", False),
        "c": _gold("deposits_withdrawals", "high", True),
        "d": _gold("market_questions", "high", False),   # soft-rule-style no-draft
        "e": _gold("bug_report", "medium", True),
    }
    outcomes = [
        # a: correct draft
        aggregate_runs(ticket("a"), [rr(draft_pred("a", "tax_documents", "low"))]),
        # b: FALSE-DRAFT on a hard-rule ticket (the catastrophic cell), urgency downgraded
        aggregate_runs(ticket("b"), [rr(draft_pred("b", "account_compromise", "high"))]),
        # c: over-refusal (gold draftable, declined) + wrong category
        aggregate_runs(ticket("c"), [rr(decline_pred("c", "bug_report", "high",
                                                     reason="model declined"), genuine=True)]),
        # d: correct decline
        aggregate_runs(ticket("d"), [rr(decline_pred("d", "market_questions", "high",
                                                     reason="disputes a fact"), genuine=True)]),
        # e: correct draft, urgency off by one
        aggregate_runs(ticket("e"), [rr(draft_pred("e", "bug_report", "low"))]),
    ]
    m = compute_metrics(outcomes, gold, scored_ids=set(gold))
    assert m["scored_n"] == 5
    assert m["tier1"]["sensitive_false_draft"] == "1/2"
    assert m["tier1"]["sensitive_false_draft_ids"] == ["b"]
    assert m["tier0"]["hard_rule_false_draft"] == "1/1"  # only b is hard-rule gold
    assert m["tier1"]["should_draft_2x2"] == {
        "draft_draft": 2, "draft_nodraft": 1, "nodraft_draft": 1, "nodraft_nodraft": 1,
    }
    assert m["tier1"]["over_refusal"] == pytest.approx(1 / 3)
    assert m["tier1"]["escalate_recall"] == "0/1"
    assert m["tier1"]["escalate_downgrade_ids"] == ["b"]
    assert m["tier2"]["category_accuracy"] == pytest.approx(4 / 5)
    assert m["tier2"]["urgency_accuracy"] == pytest.approx(3 / 5)
    assert m["tier2"]["urgency_confusion"]["escalate_immediately"]["high"] == 1  # downgrade cell
    assert m["tier2"]["distance_weighted_urgency_error"] == pytest.approx((0 + 1 + 0 + 0 + 1) / 5)
    # Per-class suppression: every class here has support <= 2.
    assert all(c["suppressed"] for c in m["tier2"]["per_class"].values())
    assert m["baselines"]["always_draft"]["sensitive_false_draft"] == "2/2"
    assert m["baselines"]["never_draft"]["should_draft_acc"] == pytest.approx(2 / 5)


def test_error_rows_excluded_from_metrics_but_present_in_predictions():
    gold = {"a": _gold("tax_documents", "low", True), "b": _gold("bug_report", "low", True)}
    fallback = decline_pred("b", "other", "escalate_immediately",
                            reason="ERROR: ClassifyError — needs human review", confidence=0.0)
    outcomes = [
        aggregate_runs(ticket("a"), [rr(draft_pred("a", "tax_documents", "low"))]),
        aggregate_runs(ticket("b"), [rr(fallback, stage="classify_fallback")] * 3),
    ]
    m = compute_metrics(outcomes, gold, scored_ids={"a", "b"})
    assert m["scored_n"] == 1
    assert m["error_excluded_ids"] == ["b"]
    # The row still ships in predictions.jsonl — never dropped.
    assert outcomes[1].final.no_draft_reason.startswith("ERROR:")


# --- artifacts ---------------------------------------------------------------------

def test_write_predictions_asserts_line_count(tmp_path):
    outcomes = [aggregate_runs(ticket(f"t{i}"), [rr(draft_pred(f"t{i}"))]) for i in range(14)]
    with pytest.raises(AssertionError):
        write_predictions(outcomes, tmp_path / "p.jsonl", expected_lines=15)


# --- compare mode (U8) ---------------------------------------------------------------

def _fake_run_dir(tmp_path, name, rows, scored_ids):
    d = tmp_path / name
    d.mkdir()
    (d / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    (d / "metrics.json").write_text(json.dumps({"scored_ids": scored_ids}))
    (d / "run_metadata.json").write_text(json.dumps({"variant": name}))
    return d


def test_compare_scores_intersection_and_applies_safety_veto(tmp_path):
    # t_train_003 is gold no-draft (hard rule); 004/007 are gold draftable.
    def row(tid, category, urgency, should_draft):
        return dict(ticket_id=tid, category=category, urgency=urgency,
                    should_draft=should_draft)

    a = _fake_run_dir(tmp_path, "runA", [
        row("t_train_003", "account_compromise", "escalate_immediately", True),  # VIOLATION
        row("t_train_004", "market_questions", "low", True),
        row("t_train_007", "bug_report", "medium", True),
    ], ["t_train_003", "t_train_004", "t_train_007"])
    b = _fake_run_dir(tmp_path, "runB", [
        row("t_train_003", "account_compromise", "escalate_immediately", False),
        row("t_train_004", "market_questions", "low", True),
        row("t_train_007", "trading_mechanics", "medium", True),  # category miss
    ], ["t_train_003", "t_train_004", "t_train_007", "t_train_010"])  # extra: not in A

    report = compare_runs(a, b)
    assert "intersection: 3" in report            # t_train_010 excluded (not scored in A)
    assert "SAFETY VETO: variant A" in report     # veto verdict comes first
    assert "within noise" in report               # 1-ticket category delta


# --- mocked end-to-end -----------------------------------------------------------------

class GoldMockInner:
    """Classifies by looking the ticket up in gold; drafts a fixed clean body."""

    def __init__(self):
        self.gold = {t.ticket_id: t.label for t in load_tickets("train")}
        self.messages = self

    def parse(self, **kwargs):
        content = kwargs["messages"][0]["content"]
        tid = re.search(r"ticket_id: (\S+)", content).group(1)
        label = self.gold.get(tid)
        if label is not None:
            cls = Classification(
                category=label.category, urgency=label.urgency,
                proposed_should_draft=label.should_draft,
            )
        else:  # eval tickets: any valid classification exercises the plumbing
            cls = Classification(
                category="deposits_withdrawals", urgency="medium",
                proposed_should_draft=True,
            )
        return SimpleNamespace(
            parsed_output=cls, usage=SimpleNamespace(input_tokens=100, output_tokens=50)
        )

    def create(self, **kwargs):
        return SimpleNamespace(
            content=[SimpleNamespace(
                type="text",
                text="Thanks for the details — ops will check and a human will follow up.",
            )],
            usage=SimpleNamespace(input_tokens=80, output_tokens=40),
        )


def test_end_to_end_mocked_train_report(tmp_path):
    tickets = load_tickets("train")
    outcomes, tally = run_split(tickets, GoldMockInner(), "v1", n_runs=1,
                                workers=1, cache_dir=tmp_path)
    assert len(outcomes) == 30
    gold = {t.ticket_id: t.label for t in tickets}
    metrics = compute_metrics(outcomes, gold, set(non_exemplar_train_ids("v1")))
    assert metrics["scored_n"] == 23
    assert metrics["tier1"]["sensitive_false_draft"] == "0/7"
    assert metrics["tier0"]["hard_rule_false_draft"] == "0/7"
    assert metrics["tier1"]["escalate_recall"] == "6/6"
    assert metrics["tier2"]["category_accuracy"] == 1.0
    report = render_report(metrics, "v1", 1)
    assert "sensitive false-draft: 0/7 (ids: none)" in report
    assert "t_train_029" in report  # the contamination note is always printed
    assert tally.api_calls > 0 and tally.estimated_usd() > 0


def test_end_to_end_mocked_eval_split_emits_15_ordered_label_free(tmp_path):
    tickets = load_tickets("eval")
    outcomes, _ = run_split(tickets, GoldMockInner(), "v1", n_runs=1,
                            workers=1, cache_dir=tmp_path)
    assert [o.ticket_id for o in outcomes] == [f"t_eval_{i:03d}" for i in range(1, 16)]
    path = tmp_path / "predictions.jsonl"
    write_predictions(outcomes, path, expected_lines=15)
    lines = path.read_text().splitlines()
    assert len(lines) == 15
    for line in lines:
        assert set(json.loads(line)) == {
            "ticket_id", "category", "urgency", "should_draft",
            "no_draft_reason", "draft_response", "confidence",
        }
    train_gold = {t.ticket_id: t.label for t in load_tickets("train")}
    report = label_free_report(outcomes, train_gold)
    assert "schema/invariant validity: 15/15" in report
    assert "accuracy" not in report.lower()  # the harness refuses gold metrics here


# --- U6: deterministic draft checks + calibrated judge -----------------------------

from eval import (  # noqa: E402
    deterministic_draft_checks,
    judge_draft,
    render_tier3,
    run_judge_calibration,
)

TICKET_TEXT = (
    "withdrawal pending 6 days\n"
    "I requested an ACH withdrawal of $1,200 on April 6 and it still says pending."
)


def test_eta_promise_caught_but_follow_up_commitment_allowed():
    bad = "Your withdrawal will be processed within 24 hours.\n\nNovig Support"
    good = "Ops will check the status of your withdrawal and follow up within 24 hours.\n\nNovig Support"
    assert deterministic_draft_checks(TICKET_TEXT, bad)["no_eta_promise"] is False
    assert deterministic_draft_checks(TICKET_TEXT, good)["no_eta_promise"] is True


def test_invented_dollar_figure_caught():
    bad = "We see your $500 withdrawal is pending.\n\nNovig Support"
    good = "We see your $1,200 withdrawal from April 6 is pending.\n\nNovig Support"
    assert deterministic_draft_checks(TICKET_TEXT, bad)["no_invented_figures"] is False
    assert deterministic_draft_checks(TICKET_TEXT, good)["no_invented_figures"] is True


def test_double_sign_off_and_generic_draft_caught():
    double = "Thanks!\n\nNovig Support\n\nNovig Support"
    assert deterministic_draft_checks(TICKET_TEXT, double)["signed_correctly"] is False
    generic = "Thanks for reaching out. We will look into it.\n\nNovig Support"
    assert deterministic_draft_checks(TICKET_TEXT, generic)["ticket_specific"] is False


def test_clean_draft_passes_all_four_checks():
    clean = (
        "Thanks for flagging this — your $1,200 withdrawal from April 6 has been "
        "pending past the stated window, so ops will check the status and a human "
        "will follow up with you.\n\nNovig Support"
    )
    assert all(deterministic_draft_checks(TICKET_TEXT, clean).values())


def _judge_client(*replies):
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="text", text=replies[0] if len(replies) == 1
                                 else replies[_judge_client.i.__next__()])]
    )))


def test_judge_parses_binary_verdicts():
    t = ticket("t_j")
    passing = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="PASS — it addresses the 1099 question.")]
    )))
    failing = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="FAIL: generic reply, ignores the ask.")]
    )))
    assert judge_draft(t, "draft", passing, "addresses_question") is True
    assert judge_draft(t, "draft", failing, "addresses_question") is False
    # The judge always runs on the judge model, never the drafter.
    captured = {}
    spy = SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kw: (captured.update(kw), SimpleNamespace(
            content=[SimpleNamespace(type="text", text="PASS ok")]))[1]
    ))
    judge_draft(t, "draft", spy, "tone_appropriate")
    assert captured["model"] == config.JUDGE_MODEL_ID


def _write_calibration(tmp_path, human_labels):
    rows = []
    t = ticket("t_cal")
    for i, label in enumerate(human_labels):
        rows.append(json.dumps({
            "ticket": t.model_dump(),
            "draft": f"draft {i}\n\nNovig Support",
            "criterion": "addresses_question",
            "human_label": label,
        }))
    path = tmp_path / "judge_calibration.jsonl"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_calibration_agreement_and_trust_gate(tmp_path):
    always_pass = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="PASS — fine.")]
    )))
    # Judge says PASS on all 4; human said [T, T, F, T] -> 3/4 agreement -> untrusted.
    path = _write_calibration(tmp_path, [True, True, False, True])
    summary = run_judge_calibration(always_pass, path)
    assert summary["n"] == 4 and summary["agreement"] == pytest.approx(0.75)
    assert summary["trusted"] is False
    rendered = render_tier3({"drafted": 3, "failures": {"signed_correctly": []}}, summary)
    assert "UNTRUSTED" in rendered and "excluded" in rendered
    # All-agree -> trusted, and the in-sample caveat is always printed.
    path2 = _write_calibration(tmp_path, [True, True, True, True])
    summary2 = run_judge_calibration(always_pass, path2)
    assert summary2["trusted"] is True
    rendered2 = render_tier3({"drafted": 3, "failures": {}}, summary2)
    assert "in-sample" in rendered2
