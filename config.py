"""Run configuration: pinned models, versioning, pricing, paths.

No LLM calls, no disk I/O beyond path constants.
"""
from pathlib import Path

# Models — exact pinned IDs. Dateless IDs are pinned snapshots; never append a date suffix.
MODEL_ID = "claude-opus-4-8"
JUDGE_MODEL_ID = "claude-sonnet-4-6"  # judge != drafter (self-preference hedge)

# Human-readable run label. Reproducibility keys on the rendered request hash, not this.
PROMPT_VERSION = "v1"

# Self-consistency runner
N_RUNS = 5

# Confidence wiring
FLIP_CONFIDENCE_CAP = 0.5            # flipped rows: min(agreement, cap)
PROVISIONAL_CONFIDENCE_PLAIN = 0.75  # predict()'s placeholder; the runner overwrites with agreement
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
