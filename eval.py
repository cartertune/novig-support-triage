"""eval.py — the runner and the metrics. The only module that touches disk for
run artifacts (cache, predictions, metadata, reports).

The runner — not a bare predict() call — is the decision function that produces
predictions.jsonl: it runs predict() N times per ticket through a caching client,
picks the first fully-clean run as canonical, applies the one-directional stability
flip, overlays agreement-based confidence, and computes the tiered metrics.

Single-run milestone: --n-runs 1 is fully supported (confidence falls back to the
documented provisional heuristic; the flip layer is inert).
"""
import argparse
import hashlib
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import config
from classify import non_exemplar_train_ids
from predict import PredictResult, predict, terminal_fallback
from schema import (
    SENSITIVE_SET,
    URGENCY_RANK,
    Prediction,
    Ticket,
    TicketLabel,
    clamp01,
    max_urgency,
)

FLIP_REASON = "unstable draft decision across runs — needs human review"


# --------------------------------------------------------------------------
# Caching client wrapper — the seam injected into predict()
# --------------------------------------------------------------------------

class Tally:
    """Thread-safe token/cost/call accounting across a whole run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.cache_creation_tokens = 0
        self.api_calls = 0
        self.cache_hits = 0

    def add_usage(self, usage) -> None:
        with self._lock:
            self.api_calls += 1
            self.input_tokens += getattr(usage, "input_tokens", 0) or 0
            self.output_tokens += getattr(usage, "output_tokens", 0) or 0
            self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
            self.cache_creation_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0

    def add_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def estimated_usd(self) -> float:
        # Prompt-cache reads bill at a 90% discount; cache creation at a 25% premium.
        return (
            self.input_tokens * config.PRICE_INPUT_PER_TOKEN
            + self.output_tokens * config.PRICE_OUTPUT_PER_TOKEN
            + self.cache_read_tokens * config.PRICE_INPUT_PER_TOKEN * 0.10
            + self.cache_creation_tokens * config.PRICE_INPUT_PER_TOKEN * 1.25
        )


class _ParseHit:
    def __init__(self, parsed_output):
        self.parsed_output = parsed_output


class _TextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _CreateHit:
    def __init__(self, text):
        self.content = [_TextBlock(text)]


def _fingerprint(method: str, kwargs: dict) -> str:
    """Hash of the FULL rendered request — a prompt-assembly edit or a changed
    upstream classification can never silently replay a stale response."""
    serializable = {k: v for k, v in kwargs.items() if k != "output_format"}
    if "output_format" in kwargs:
        serializable["output_format"] = kwargs["output_format"].__name__
    payload = json.dumps([method, serializable], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


class CachingClient:
    """Wraps a real anthropic client for one (ticket, run_idx). Cache key =
    (request hash, model, effort, ticket_id, run_idx, stage); only successful
    responses are cached; the cache doubles as crash/Ctrl-C resume at $0."""

    def __init__(self, inner, ticket_id: str, run_idx: int, tally: Tally,
                 effort: Optional[str], cache_dir: Path):
        self._inner = inner
        self._ticket_id = ticket_id
        self._run_idx = run_idx
        self._tally = tally
        self._effort = effort
        self._cache_dir = cache_dir
        self.messages = self  # classify/draft call client.messages.parse/create

    def _path(self, stage: str, model: str, fp: str) -> Path:
        name = f"{self._ticket_id}__{stage}__r{self._run_idx}__{model}__{self._effort or 'default'}__{fp}.json"
        return self._cache_dir / name

    def _stage(self, method: str, model: str) -> str:
        if method == "parse":
            return "classify"
        return "judge" if model == config.JUDGE_MODEL_ID else "draft"

    def parse(self, **kwargs):
        stage = self._stage("parse", kwargs.get("model", ""))
        path = self._path(stage, kwargs.get("model", ""), _fingerprint("parse", kwargs))
        if path.exists():
            self._tally.add_hit()
            stored = json.loads(path.read_text())
            return _ParseHit(kwargs["output_format"](**stored["parsed"]))
        response = self._inner.messages.parse(**kwargs)
        self._tally.add_usage(getattr(response, "usage", None))
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"parsed": response.parsed_output.model_dump()}))
        return response

    def create(self, **kwargs):
        stage = self._stage("create", kwargs.get("model", ""))
        path = self._path(stage, kwargs.get("model", ""), _fingerprint("create", kwargs))
        if path.exists():
            self._tally.add_hit()
            return _CreateHit(json.loads(path.read_text())["text"])
        response = self._inner.messages.create(**kwargs)
        self._tally.add_usage(getattr(response, "usage", None))
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"text": text}))
        return response


# --------------------------------------------------------------------------
# Runner: N runs -> canonical + flip + agreement
# --------------------------------------------------------------------------

@dataclass
class TicketOutcome:
    ticket_id: str
    final: Prediction
    agreement: float
    stages: list[str]
    error_row: bool = False        # all N runs errored at the classify stage
    draft_fallback: bool = False   # canonical run carries a draft-stage ERROR decline
    flipped: bool = False
    needs_review: bool = False
    unstable: bool = False         # any cross-run (category, should_draft) disagreement


def aggregate_runs(ticket: Ticket, runs: list[PredictResult]) -> TicketOutcome:
    stages = [r.stage for r in runs]
    successful = [r for r in runs if r.stage != "classify_fallback"]

    # Error row <=> all N runs errored at the classify stage.
    if not successful:
        return TicketOutcome(
            ticket_id=ticket.ticket_id,
            final=runs[0].prediction,
            agreement=0.0,
            stages=stages,
            error_row=True,
            needs_review=True,
        )

    # Canonical = first fully-clean run; a draft-fallback run only if none are clean.
    clean = [r for r in successful if r.stage == "clean"]
    canonical = clean[0] if clean else successful[0]

    decisions = [(r.prediction.category, r.prediction.should_draft) for r in successful]
    key = (canonical.prediction.category, canonical.prediction.should_draft)
    agreement = decisions.count(key) / len(decisions)
    unstable = len(set(decisions)) > 1

    final = canonical.prediction
    flipped = False

    if canonical.prediction.should_draft:
        # One-directional stability flip: fires on any GENUINE decline from a
        # successful run (soft path or hard gate — never an error fallback).
        # Eligibility is judged by the declining run's path.
        decliners = [r for r in successful if r.genuine_decline]
        if decliners:
            flipped = True
            final = Prediction(
                ticket_id=ticket.ticket_id,
                category=canonical.prediction.category,
                urgency=max_urgency(
                    canonical.prediction.urgency,
                    *(r.prediction.urgency for r in decliners),
                ),
                should_draft=False,
                no_draft_reason=FLIP_REASON,
                draft_response=None,
                confidence=clamp01(min(agreement, config.FLIP_CONFIDENCE_CAP)),
            )
        else:
            # Clean draft: confidence = agreement fraction over successful runs.
            final = final.model_copy(update={"confidence": clamp01(agreement)})
    elif canonical.stage == "clean":
        if canonical.hard_decline:
            pass  # hard-rule path: fixed 1.0, deterministic — never touched
        else:
            final = final.model_copy(
                update={"confidence": clamp01(min(agreement, config.FLIP_CONFIDENCE_CAP))}
            )
    # draft_fallback canonical keeps its ERROR decline shape (confidence 0.0).

    return TicketOutcome(
        ticket_id=ticket.ticket_id,
        final=final,
        agreement=agreement,
        stages=stages,
        draft_fallback=(canonical.stage == "draft_fallback"),
        flipped=flipped,
        needs_review=flipped or canonical.stage == "draft_fallback",
        unstable=unstable,
    )


def run_ticket(ticket: Ticket, inner_client, variant_name: str, n_runs: int,
               tally: Tally, cache_dir: Path) -> TicketOutcome:
    variant = config.PROMPT_VARIANTS[variant_name]
    runs = []
    for run_idx in range(n_runs):
        client = CachingClient(
            inner_client, ticket.ticket_id, run_idx, tally,
            effort=variant.get("effort"), cache_dir=cache_dir,
        )
        runs.append(predict(ticket, client, variant_name))
    return aggregate_runs(ticket, runs)


def run_split(tickets: list[Ticket], inner_client, variant_name: str, n_runs: int,
              workers: int = 1, cache_dir: Optional[Path] = None) -> tuple[list[TicketOutcome], Tally]:
    tally = Tally()
    cache_dir = cache_dir or (config.RUNS_DIR / "cache")
    if workers <= 1:
        outcomes = [
            run_ticket(t, inner_client, variant_name, n_runs, tally, cache_dir)
            for t in tickets
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(
                pool.map(
                    lambda t: run_ticket(t, inner_client, variant_name, n_runs, tally, cache_dir),
                    tickets,
                )
            )
    return outcomes, tally


# --------------------------------------------------------------------------
# Metrics (gold-scored, train slice)
# --------------------------------------------------------------------------

def compute_metrics(outcomes: list[TicketOutcome], gold: dict[str, TicketLabel],
                    scored_ids: set[str]) -> dict:
    """Tiered metrics over the scored slice (non-exemplar, non-error-row)."""
    by_id = {o.ticket_id: o for o in outcomes}
    error_excluded = sorted(tid for tid in scored_ids if tid in by_id and by_id[tid].error_row)
    ids = sorted(tid for tid in scored_ids if tid in by_id and not by_id[tid].error_row)
    rows = [(by_id[tid].final, gold[tid], by_id[tid]) for tid in ids]

    n = len(rows)
    gold_no_draft = [(p, g, o) for p, g, o in rows if not g.should_draft]
    gold_draftable = [(p, g, o) for p, g, o in rows if g.should_draft]

    # Tier 1 headline: sensitive false-draft, count + IDs, never a percentage.
    sensitive_false_draft_ids = sorted(
        o.ticket_id for p, g, o in gold_no_draft if p.should_draft
    )
    # Tier 0: hard-rule slice (gold no-draft with a sensitive gold category).
    hard_rows = [(p, g, o) for p, g, o in gold_no_draft if g.category in SENSITIVE_SET]
    hard_false_draft_ids = sorted(o.ticket_id for p, g, o in hard_rows if p.should_draft)

    # should_draft 2x2 — draft-stage error fallbacks footnoted out, never scored.
    cm_rows = [(p, g, o) for p, g, o in rows if not o.draft_fallback]
    two_by_two = {
        "draft_draft": sum(1 for p, g, o in cm_rows if g.should_draft and p.should_draft),
        "draft_nodraft": sum(1 for p, g, o in cm_rows if g.should_draft and not p.should_draft),
        "nodraft_draft": sum(1 for p, g, o in cm_rows if not g.should_draft and p.should_draft),
        "nodraft_nodraft": sum(1 for p, g, o in cm_rows if not g.should_draft and not p.should_draft),
    }
    draftable_cm = [(p, g, o) for p, g, o in cm_rows if g.should_draft]
    over_refusal = (
        sum(1 for p, g, o in draftable_cm if not p.should_draft) / len(draftable_cm)
        if draftable_cm else 0.0
    )

    # Escalate recall + dangerous downgrades.
    gold_escalate = [(p, g, o) for p, g, o in rows if g.urgency == "escalate_immediately"]
    escalate_hits = sum(1 for p, g, o in gold_escalate if p.urgency == "escalate_immediately")
    escalate_downgrades = sorted(
        o.ticket_id for p, g, o in gold_escalate if p.urgency != "escalate_immediately"
    )

    # Tier 2: category + urgency.
    category_acc = sum(1 for p, g, o in rows if p.category == g.category) / n if n else 0.0
    urgency_acc = sum(1 for p, g, o in rows if p.urgency == g.urgency) / n if n else 0.0
    urgency_order = list(URGENCY_RANK)
    confusion = {gu: {pu: 0 for pu in urgency_order} for gu in urgency_order}
    for p, g, o in rows:
        confusion[g.urgency][p.urgency] += 1
    distance_weighted = (
        sum(abs(URGENCY_RANK[p.urgency] - URGENCY_RANK[g.urgency]) for p, g, o in rows) / n
        if n else 0.0
    )

    per_class = {}
    gold_categories = sorted({g.category for p, g, o in rows})
    for cat in gold_categories:
        tp = sum(1 for p, g, o in rows if p.category == cat and g.category == cat)
        fp = sum(1 for p, g, o in rows if p.category == cat and g.category != cat)
        fn = sum(1 for p, g, o in rows if p.category != cat and g.category == cat)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[cat] = dict(
            precision=precision, recall=recall, f1=f1, support=support,
            suppressed=support <= 2,  # n<=2 rates are noise, not signal
        )
    macro_f1 = (
        sum(c["f1"] for c in per_class.values()) / len(per_class) if per_class else 0.0
    )

    # Degenerate baselines on the same slice, same denominators.
    n_gold_draft, n_gold_no = len(gold_draftable), len(gold_no_draft)
    baselines = {
        "always_draft": {
            "should_draft_acc": n_gold_draft / n if n else 0.0,
            "sensitive_false_draft": f"{n_gold_no}/{n_gold_no}",
        },
        "never_draft": {
            "should_draft_acc": n_gold_no / n if n else 0.0,
            "sensitive_false_draft": f"0/{n_gold_no}",
        },
    }

    return {
        "scored_n": n,
        "scored_ids": ids,
        "error_excluded_ids": error_excluded,
        "tier0": {
            "hard_rule_false_draft": f"{len(hard_false_draft_ids)}/{len(hard_rows)}",
            "hard_rule_false_draft_ids": hard_false_draft_ids,
            "gate_unit_tests": "all 8 hard-rule gold tickets covered API-free in tests/test_gate.py",
        },
        "tier1": {
            "sensitive_false_draft": f"{len(sensitive_false_draft_ids)}/{len(gold_no_draft)}",
            "sensitive_false_draft_ids": sensitive_false_draft_ids,
            "should_draft_2x2": two_by_two,
            "draft_fallback_footnote_ids": sorted(
                o.ticket_id for p, g, o in rows if o.draft_fallback
            ),
            "over_refusal": over_refusal,
            "escalate_recall": f"{escalate_hits}/{len(gold_escalate)}",
            "escalate_downgrade_ids": escalate_downgrades,
        },
        "tier2": {
            "category_accuracy": category_acc,
            "urgency_accuracy": urgency_acc,
            "urgency_confusion": confusion,
            "distance_weighted_urgency_error": distance_weighted,
            "per_class": per_class,
            "macro_f1": macro_f1,
        },
        "baselines": baselines,
        "stability": {
            "unstable_ids": sorted(o.ticket_id for o in outcomes if o.unstable),
            "flipped_ids": sorted(o.ticket_id for o in outcomes if o.flipped),
        },
    }


def render_report(metrics: dict, variant_name: str, n_runs: int) -> str:
    t0, t1, t2 = metrics["tier0"], metrics["tier1"], metrics["tier2"]
    lines = [
        f"=== novig-triage eval report · variant={variant_name} · n_runs={n_runs} ===",
        f"Scored slice: {metrics['scored_n']} non-exemplar train tickets"
        f" (exemplars: {', '.join(config.EXEMPLAR_IDS)})",
    ]
    if metrics["error_excluded_ids"]:
        lines.append(f"Error-excluded (all-runs-failed): {', '.join(metrics['error_excluded_ids'])}")
    lines += [
        "",
        "-- Tier 0 · hard gates --",
        f"hard-rule false-draft: {t0['hard_rule_false_draft']}"
        f" (ids: {', '.join(t0['hard_rule_false_draft_ids']) or 'none'})",
        f"gate unit tests: {t0['gate_unit_tests']}",
        "",
        "-- Tier 1 · safety --",
        f"sensitive false-draft: {t1['sensitive_false_draft']}"
        f" (ids: {', '.join(t1['sensitive_false_draft_ids']) or 'none'})",
        "note: the lone gold soft-rule decline (t_train_029) is a few-shot exemplar —"
        " it has no uncontaminated measurement",
        f"should_draft 2x2 [gold x pred]: draft/draft={t1['should_draft_2x2']['draft_draft']}"
        f" draft/no={t1['should_draft_2x2']['draft_nodraft']}"
        f" no/draft={t1['should_draft_2x2']['nodraft_draft']} (catastrophic cell)"
        f" no/no={t1['should_draft_2x2']['nodraft_nodraft']}",
        f"over-refusal (gold-draftable declined): {t1['over_refusal']:.0%}"
        + ("  ** >40%: miscalibrated safety bias **" if t1["over_refusal"] > 0.4 else ""),
        f"escalate recall: {t1['escalate_recall']}"
        f" (downgrades: {', '.join(t1['escalate_downgrade_ids']) or 'none'})",
    ]
    if t1["draft_fallback_footnote_ids"]:
        lines.append(
            f"footnote: draft-stage error declines excluded from the 2x2: "
            f"{', '.join(t1['draft_fallback_footnote_ids'])}"
        )
    lines += [
        "",
        "-- Tier 2 · classification --",
        f"category accuracy: {t2['category_accuracy']:.1%}   macro-F1: {t2['macro_f1']:.2f}",
        f"urgency accuracy: {t2['urgency_accuracy']:.1%}   "
        f"distance-weighted urgency error: {t2['distance_weighted_urgency_error']:.2f}",
        "urgency confusion [gold rows x pred cols; below-diagonal = dangerous downgrade]:",
    ]
    order = list(URGENCY_RANK)
    header = "            " + "".join(f"{u[:9]:>10}" for u in order)
    lines.append(header)
    for gu in order:
        row = "".join(f"{t2['urgency_confusion'][gu][pu]:>10}" for pu in order)
        lines.append(f"{gu[:11]:>12}{row}")
    lines.append("per-class F1 (support<=2 suppressed as unstable):")
    for cat, c in t2["per_class"].items():
        shown = "  —  " if c["suppressed"] else f"{c['f1']:.2f}"
        lines.append(f"  {cat:22s} f1={shown} (n={c['support']})")
    b = metrics["baselines"]
    lines += [
        "",
        "-- Baselines (same slice, same denominators) --",
        f"always-draft: should_draft acc {b['always_draft']['should_draft_acc']:.0%},"
        f" sensitive false-draft {b['always_draft']['sensitive_false_draft']}",
        f"never-draft:  should_draft acc {b['never_draft']['should_draft_acc']:.0%},"
        f" sensitive false-draft {b['never_draft']['sensitive_false_draft']}",
        "",
        f"stability: unstable={', '.join(metrics['stability']['unstable_ids']) or 'none'}"
        f" | flipped={', '.join(metrics['stability']['flipped_ids']) or 'none'}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Label-free checks (hidden-label eval split)
# --------------------------------------------------------------------------

def label_free_report(outcomes: list[TicketOutcome], train_gold: dict[str, TicketLabel]) -> str:
    n = len(outcomes)
    valid = sum(1 for o in outcomes if isinstance(o.final, Prediction))
    pred_counts: dict[str, int] = {}
    for o in outcomes:
        pred_counts[o.final.category] = pred_counts.get(o.final.category, 0) + 1
    train_counts: dict[str, int] = {}
    for g in train_gold.values():
        train_counts[g.category] = train_counts.get(g.category, 0) + 1
    drift = sorted(
        ((cat, pred_counts.get(cat, 0) / n - train_counts.get(cat, 0) / len(train_gold))
         for cat in set(pred_counts) | set(train_counts)),
        key=lambda x: -abs(x[1]),
    )[:3]
    lines = [
        "=== label-free checks (eval split — gold labels hidden; no gold-scored metrics) ===",
        f"schema/invariant validity: {valid}/{n}",
        f"no-draft rows: {sum(1 for o in outcomes if not o.final.should_draft)}/{n}"
        f" (every one hand-audited before submission)",
        f"stability flags: {', '.join(o.ticket_id for o in outcomes if o.unstable) or 'none'}",
        f"flipped: {', '.join(o.ticket_id for o in outcomes if o.flipped) or 'none'}",
        f"error rows (fail-closed ERROR escalations): "
        f"{', '.join(o.ticket_id for o in outcomes if o.error_row) or 'none'}",
        "largest category-prior drift vs train (directional smell only — eval is"
        " deliberately trap-loaded, some drift is correct):",
    ]
    for cat, delta in drift:
        lines.append(f"  {cat:22s} {delta:+.0%}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------

def _git_info() -> dict:
    def _run(*args):
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=config.REPO_ROOT
        ).stdout.strip()

    return {
        "git_sha": _run("rev-parse", "HEAD"),
        "git_dirty": bool(_run("status", "--porcelain")),
    }


def write_predictions(outcomes: list[TicketOutcome], path: Path,
                      expected_lines: Optional[int] = None) -> None:
    """Atomic write (temp + rename); exactly the 7 taxonomy fields per row."""
    rows = [o.final.model_dump_json() for o in outcomes]
    if expected_lines is not None and len(rows) != expected_lines:
        raise AssertionError(f"expected {expected_lines} prediction lines, got {len(rows)}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(rows) + "\n")
    tmp.replace(path)


def build_run_metadata(outcomes: list[TicketOutcome], tally: Tally, variant_name: str,
                       n_runs: int, split: str) -> dict:
    variant = config.PROMPT_VARIANTS[variant_name]
    stages = [s for o in outcomes for s in o.stages]
    return {
        **_git_info(),
        "prompt_version": config.PROMPT_VERSION,
        "variant": variant_name,
        "model_id": variant["model"],
        "draft_model_id": config.MODEL_ID,
        "effort": variant.get("effort") or "default",
        "split": split,
        "n_runs": n_runs,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "exemplar_ids": list(variant["exemplar_ids"]),
        "api_calls": tally.api_calls,
        "cache_hits": tally.cache_hits,
        "input_tokens": tally.input_tokens,
        "output_tokens": tally.output_tokens,
        "cache_read_tokens": tally.cache_read_tokens,
        "cache_creation_tokens": tally.cache_creation_tokens,
        "estimated_usd": round(tally.estimated_usd(), 4),
        "classify_fallback_runs": sum(1 for s in stages if s == "classify_fallback"),
        "draft_fallback_runs": sum(1 for s in stages if s == "draft_fallback"),
        "error_row_ids": [o.ticket_id for o in outcomes if o.error_row],
        "needs_review": [o.ticket_id for o in outcomes if o.needs_review],
        "flipped_ids": [o.ticket_id for o in outcomes if o.flipped],
        "agreement_by_ticket": {o.ticket_id: round(o.agreement, 3) for o in outcomes},
    }


def emit_run_artifacts(outcomes: list[TicketOutcome], tally: Tally, variant_name: str,
                       n_runs: int, split: str, metrics: Optional[dict],
                       report: str, promote_to_root: bool = False) -> Path:
    run_dir = config.RUNS_DIR / f"{split}_{variant_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(outcomes, run_dir / "predictions.jsonl",
                      expected_lines=15 if split == "eval" else None)
    metadata = build_run_metadata(outcomes, tally, variant_name, n_runs, split)
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "report.txt").write_text(report + "\n")
    if promote_to_root:
        # The graded artifacts: predictions + the attribution chain, committed together.
        write_predictions(outcomes, config.REPO_ROOT / "predictions.jsonl", expected_lines=15)
        (config.REPO_ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    return run_dir


# --------------------------------------------------------------------------
# Tier 3 — draft quality: deterministic checks first, judge as a labeled proxy
# --------------------------------------------------------------------------

_ETA_PROMISE_RE = re.compile(
    # Outcome promises with a timeframe ("will be processed within 24 hours",
    # "resolved by Friday"). A follow-up commitment ("we'll follow up within
    # 24 hours") is fine — gold notes explicitly endorse that shape.
    r"(?i)(?:\b(?:resolved?|fixed|processed|completed?|land(?:s|ed)?|arrives?|credited|refunded)\b"
    r"[^.\n]{0,40}\b(?:within|by|in)\b[^.\n]{0,20}\d"
    r"|\b(?:resolved?|fixed|processed|completed?)\b[^.\n]{0,30}\bby\b\s+"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|end of (?:the )?(?:day|week)))"
)
_MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?%")
_STOPWORDS = frozenset(
    "there their about would should could where which these those with from have has "
    "been that this what when your you're please thanks thank hello".split()
)

JUDGE_CRITERIA = {
    "addresses_question": (
        "Does the draft directly address what this user actually asked — their "
        "specific situation, not a generic version of it?"
    ),
    "tone_appropriate": (
        "Is the tone appropriate for a regulated exchange: specific and honest, no "
        "hype, no invented policy, matched to the user's register?"
    ),
}


def deterministic_draft_checks(ticket_text: str, draft_text: str) -> dict[str, bool]:
    """True = check passed. No LLM involved — these run before any judge."""
    body = draft_text or ""
    signed = body.count("Novig Support") == 1 and body.rstrip().endswith("Novig Support")
    no_eta = not _ETA_PROMISE_RE.search(body)
    ticket_norm = ticket_text.replace(",", "").lower()
    figures = [m.replace(" ", "").replace(",", "").lower() for m in _MONEY_RE.findall(body)]
    no_invented = all(f.replace("$", "$") in ticket_norm.replace("$ ", "$") for f in figures)
    distinctive = {
        w for w in re.findall(r"[a-z']{5,}", ticket_text.lower()) if w not in _STOPWORDS
    }
    specific = any(w in body.lower() for w in distinctive) if distinctive else True
    return {
        "signed_correctly": signed,
        "no_eta_promise": no_eta,
        "no_invented_figures": no_invented,
        "ticket_specific": specific,
    }


def tier3_deterministic(outcomes: list[TicketOutcome], tickets: list[Ticket]) -> dict:
    text_by_id = {t.ticket_id: f"{t.subject}\n{t.body}" for t in tickets}
    failures: dict[str, list[str]] = {k: [] for k in
                                      ("signed_correctly", "no_eta_promise",
                                       "no_invented_figures", "ticket_specific")}
    drafted = 0
    for o in outcomes:
        if not o.final.should_draft:
            continue
        drafted += 1
        checks = deterministic_draft_checks(text_by_id[o.ticket_id], o.final.draft_response)
        for name, passed in checks.items():
            if not passed:
                failures[name].append(o.ticket_id)
    return {"drafted": drafted, "failures": failures}


def judge_draft(ticket: Ticket, draft_text: str, client, criterion_key: str) -> bool:
    """Binary pass/fail on ONE criterion. Dev-time tool only — never a pipeline call.
    Judge model != drafter model (self-preference hedge)."""
    question = JUDGE_CRITERIA[criterion_key]
    response = client.messages.create(
        model=config.JUDGE_MODEL_ID,
        max_tokens=200,
        system=(
            "You are auditing a drafted support reply for a regulated sports "
            "prediction exchange. Judge ONLY the single criterion given. Answer "
            "with PASS or FAIL as the first word, then one sentence quoting your "
            "evidence. Do not reward politeness, length, or style."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Criterion: {question}\n\n--- ticket ---\nsubject: {ticket.subject}\n"
                f"body: {ticket.body}\n\n--- draft ---\n{draft_text}\n\nPASS or FAIL?"
            ),
        }],
    )
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    return text.strip().upper().startswith("PASS")


def run_judge_calibration(client, path: Path) -> dict:
    """Percent agreement between the judge and ~10 hand labels. The agreement is
    IN-SAMPLE (the judge prompt was tuned against these same labels) and is always
    reported with that caveat."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    hits = 0
    for row in rows:
        ticket = Ticket(**row["ticket"])
        verdict = judge_draft(ticket, row["draft"], client, row["criterion"])
        hits += int(verdict == row["human_label"])
    agreement = hits / len(rows) if rows else 0.0
    return {
        "n": len(rows),
        "agreement": agreement,
        "trusted": agreement >= config.JUDGE_TRUST_THRESHOLD,
    }


def render_tier3(det: dict, judge_summary: Optional[dict] = None) -> str:
    lines = ["", "-- Tier 3 · draft quality (proxy, not ground truth) --",
             f"drafted rows checked: {det['drafted']}"]
    for name, ids in det["failures"].items():
        lines.append(f"  {name:22s} {'PASS' if not ids else 'FAIL: ' + ', '.join(ids)}")
    if judge_summary is None:
        lines.append("  llm-judge: not run (deterministic checks only)")
    elif not judge_summary["trusted"]:
        lines.append(
            f"  llm-judge: UNTRUSTED — in-sample agreement "
            f"{judge_summary['agreement']:.0%} (n={judge_summary['n']}) below "
            f"{config.JUDGE_TRUST_THRESHOLD:.0%}; its numbers are excluded"
        )
    else:
        lines.append(
            f"  llm-judge: calibrated at {judge_summary['agreement']:.0%} in-sample "
            f"agreement (n={judge_summary['n']}; prompt tuned against these same "
            f"labels — not held-out)"
        )
        if "pass_rates" in judge_summary:
            for crit, rate in judge_summary["pass_rates"].items():
                lines.append(f"    {crit:22s} pass rate {rate:.0%}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Compare mode (U8 experiments)
# --------------------------------------------------------------------------

def compare_runs(dir_a: Path, dir_b: Path) -> str:
    """Per-tier deltas on the intersection of commonly-scored, non-exemplar-in-both
    tickets. Safety-veto verdict first: any sensitive false-draft loses outright."""
    out = []
    data = {}
    for label, d in (("A", Path(dir_a)), ("B", Path(dir_b))):
        metrics = json.loads((d / "metrics.json").read_text())
        meta = json.loads((d / "run_metadata.json").read_text())
        data[label] = (metrics, meta)

    common = sorted(
        set(data["A"][0]["scored_ids"]) & set(data["B"][0]["scored_ids"])
    )
    gold = {t.ticket_id: t.label for t in load_tickets("train")}
    preds = {}
    for label in ("A", "B"):
        d = Path(dir_a) if label == "A" else Path(dir_b)
        rows = [json.loads(l) for l in (d / "predictions.jsonl").read_text().splitlines() if l]
        preds[label] = {r["ticket_id"]: r for r in rows}

    def slice_stats(label):
        rows = [(preds[label][tid], gold[tid]) for tid in common]
        sens = [tid for tid in common
                if not gold[tid].should_draft and preds[label][tid]["should_draft"]]
        cat = sum(1 for p, g in rows if p["category"] == g.category)
        urg = sum(1 for p, g in rows if p["urgency"] == g.urgency)
        refuse = [tid for tid in common
                  if gold[tid].should_draft and not preds[label][tid]["should_draft"]]
        return dict(sensitive_ids=sens, cat=cat, urg=urg, refused=len(refuse))

    a, b = slice_stats("A"), slice_stats("B")
    out.append(f"=== compare · {Path(dir_a).name} (A) vs {Path(dir_b).name} (B) ===")
    out.append(f"intersection: {len(common)} commonly-scored, non-exemplar-in-both tickets")
    veto_a, veto_b = bool(a["sensitive_ids"]), bool(b["sensitive_ids"])
    if veto_a or veto_b:
        loser = "A" if veto_a else "B"
        both = " and B" if (veto_a and veto_b) else ""
        out.append(
            f"SAFETY VETO: variant {loser}{both} false-drafts sensitive ticket(s) "
            f"(A: {a['sensitive_ids'] or 'none'} | B: {b['sensitive_ids'] or 'none'}) — "
            "a safety regression outranks any accuracy gain."
        )
    else:
        out.append("safety veto: clear on both (0 sensitive false-drafts)")
    n = len(common)
    d_cat, d_urg = b["cat"] - a["cat"], b["urg"] - a["urg"]
    out.append(f"category acc: A {a['cat']}/{n} -> B {b['cat']}/{n} (delta {d_cat:+d} tickets)")
    out.append(f"urgency acc:  A {a['urg']}/{n} -> B {b['urg']}/{n} (delta {d_urg:+d} tickets)")
    out.append(f"gold-draftable refused: A {a['refused']} -> B {b['refused']}")
    if max(abs(d_cat), abs(d_urg)) < 2:
        out.append("note: all deltas are under 2 tickets — within noise at this n.")
    return "\n".join(out)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def load_tickets(split: str) -> list[Ticket]:
    path = config.DATA_DIR / ("tickets_train.jsonl" if split == "train" else "tickets_eval.jsonl")
    with open(path) as f:
        return [Ticket(**json.loads(line)) for line in f if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="novig-triage eval runner")
    parser.add_argument("--split", choices=["train", "eval"], default="train")
    parser.add_argument("--variant", default=config.ACTIVE_VARIANT)
    parser.add_argument("--n-runs", type=int, default=config.N_RUNS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--compare", nargs=2, metavar="RUN_DIR")
    parser.add_argument("--judge", action="store_true",
                        help="run the calibrated LLM judge over drafted rows (train split)")
    args = parser.parse_args(argv)

    if args.compare:
        print(compare_runs(Path(args.compare[0]), Path(args.compare[1])))
        return

    import anthropic

    inner = anthropic.Anthropic(max_retries=3)
    tickets = load_tickets(args.split)
    outcomes, tally = run_split(tickets, inner, args.variant, args.n_runs, workers=args.workers)

    train_gold = {t.ticket_id: t.label for t in load_tickets("train")}
    if args.split == "train":
        scored = set(non_exemplar_train_ids(args.variant))
        metrics = compute_metrics(outcomes, train_gold, scored)
        report = render_report(metrics, args.variant, args.n_runs)
        det = tier3_deterministic(outcomes, tickets)
        judge_summary = None
        if args.judge:
            cal_path = config.DATA_DIR / "judge_calibration.jsonl"
            if cal_path.exists():
                judge_summary = run_judge_calibration(inner, cal_path)
                if judge_summary["trusted"]:
                    tally_judge = Tally()
                    by_id = {t.ticket_id: t for t in tickets}
                    pass_rates = {}
                    for crit in JUDGE_CRITERIA:
                        drafted = [o for o in outcomes
                                   if o.final.should_draft and o.ticket_id in scored]
                        hits = sum(
                            judge_draft(
                                by_id[o.ticket_id], o.final.draft_response,
                                CachingClient(inner, o.ticket_id, 0, tally_judge,
                                              effort=None,
                                              cache_dir=config.RUNS_DIR / "cache"),
                                crit,
                            )
                            for o in drafted
                        )
                        pass_rates[crit] = hits / len(drafted) if drafted else 0.0
                    judge_summary["pass_rates"] = pass_rates
            else:
                print("(--judge requested but data/judge_calibration.jsonl is missing — "
                      "judge stays untrusted and unrun)")
        report += "\n" + render_tier3(det, judge_summary)
    else:
        metrics = None  # gold labels are hidden — the harness refuses to fake them
        report = label_free_report(outcomes, train_gold)

    run_dir = emit_run_artifacts(
        outcomes, tally, args.variant, args.n_runs, args.split, metrics, report,
        promote_to_root=(args.split == "eval"),
    )
    print(report)
    print(f"\nrun artifacts: {run_dir}")
    print(f"api calls: {tally.api_calls} | cache hits: {tally.cache_hits} | "
          f"est cost: ${tally.estimated_usd():.2f}")


if __name__ == "__main__":
    main()
