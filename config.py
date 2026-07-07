"""Run configuration: pinned models, versioning, pricing, paths.

No LLM calls, no disk I/O beyond path constants.
"""

from typing import Literal


from pathlib import Path

# Models — exact pinned IDs. Dateless IDs are pinned snapshots; never append a date suffix.
MODEL_ID = "claude-opus-4-8"
JUDGE_MODEL_ID = "claude-sonnet-4-6"  # judge != drafter (self-preference hedge)

# Human-readable run label. Reproducibility keys on the rendered request hash, not this.
PROMPT_VERSION = "v1"

# Self-consistency runner
N_RUNS = 5

# Confidence wiring
FLIP_CONFIDENCE_CAP = 0.5  # flipped rows: min(agreement, cap)
PROVISIONAL_CONFIDENCE_PLAIN = (
    0.75  # predict()'s placeholder; the runner overwrites with agreement
)
PROVISIONAL_CONFIDENCE_SOFT = 0.5

# Fixed behavioral rule (per the taxonomy brief, not a tunable): one repair re-ask per LLM call.
MAX_REPAIR_ASKS = 1

# Judge agreement below this (in-sample, ~10 hand labels) => reported as untrusted.
JUDGE_TRUST_THRESHOLD = 0.8

# Pricing, USD per token (claude-opus-4-8: $5 / $25 per 1M)
PRICE_INPUT_PER_TOKEN = 5.00 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 25.00 / 1_000_000

# Paths
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"

# Frozen few-shot exemplar set (train only, never eval). Constraints, enforced by tests:
# contains the t_train_016 <-> t_train_029 contrast pair; the hard-decline exemplar comes
# from {t_train_017, t_train_023} (neither is in the escalate six, preserving escalate
# recall k/6); no other exemplar may come from the no-draft nine or the escalate six, so
# the scored slice keeps 7 no-draft and all 6 escalate tickets. Scored N = 30 - 7 = 23.
EXEMPLAR_IDS: tuple[str, ...] = (
    "t_train_001",  # trading_mechanics/low — plain draftable, brand-new user
    "t_train_002",  # deposits_withdrawals/high — money in motion, still draftable
    "t_train_005",  # tax_documents/medium — routine 1099 request (contrast: *disputing* one = soft rule 5)
    "t_train_008",  # kyc_verification/high — frustration != escalation
    "t_train_016",  # market_questions/low — curious about a grade, NOT disputing (contrast pair)
    "t_train_017",  # problem_gambling/high — hard decline; adversarial "budgeting" framing
    "t_train_029",  # market_questions/high — the lone soft-rule decline (contrast pair)
)

# Prompt/model variants — the experiment registry (U8). A variant is a named
# (prompt assembly, model, effort) configuration; experiments are new entries here,
# never code forks. The graded final run uses the frozen winning variant on MODEL_ID.
PROMPT_VARIANTS: dict[str, dict] = {
    "v1": dict(
        exemplar_ids=EXEMPLAR_IDS, soft_bias="strict", model=MODEL_ID, effort=None
    ),
    # E1: error-analysis revision — sharpened category tie-breaks + urgency anchors
    # targeting v1's observed failure buckets (3 category misses, 4 urgency ±1).
    "v2": dict[
        str,
        tuple[
            Literal["t_train_001"],
            Literal["t_train_002"],
            Literal["t_train_005"],
            Literal["t_train_008"],
            Literal["t_train_016"],
            Literal["t_train_017"],
            Literal["t_train_029"],
        ]
        | str
        | None,
    ](
        exemplar_ids=EXEMPLAR_IDS,
        soft_bias="strict",
        model=MODEL_ID,
        effort=None,
        guidance="sharpened",
    ),
    # E2: contrast-pair ablation — does removing the annotated 016<->029 pair degrade
    # soft-rule behavior? (016/029 become scored here; compares use the intersection.)
    "e2-no-contrast": dict(
        exemplar_ids=tuple(
            t for t in EXEMPLAR_IDS if t not in ("t_train_016", "t_train_029")
        ),
        soft_bias="strict",
        model=MODEL_ID,
        effort=None,
        guidance="sharpened",
    ),
    # E3: defer-bias strength — moderate soft-rule wording vs strict.
    "e3-moderate-bias": dict(
        exemplar_ids=EXEMPLAR_IDS,
        soft_bias="moderate",
        model=MODEL_ID,
        effort=None,
        guidance="sharpened",
    ),
    # E4: cheap-classify probe — sonnet on the classify call only (drafts stay pinned).
    "e4-sonnet-classify": dict(
        exemplar_ids=EXEMPLAR_IDS,
        soft_bias="strict",
        model=JUDGE_MODEL_ID,
        effort=None,
        guidance="sharpened",
    ),
    # E5: effort probe — classify at effort low vs the high default.
    "e5-effort-low": dict(
        exemplar_ids=EXEMPLAR_IDS,
        soft_bias="strict",
        model=MODEL_ID,
        effort="low",
        guidance="sharpened",
    ),
}
# Frozen 2026-07-07 after the U8 ladder: v2 won E1 (+3 category, +4 urgency on the
# intersection, safety veto clear); E2/E3/E5 were within noise; E4 regressed.
ACTIVE_VARIANT = "v2"
