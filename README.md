# novig-triage — THM-002 LLM support-ticket triage

Two LLM calls (classify → draft) around a **deterministic safety gate in pure code**,
behind a pure `predict(ticket, client) -> PredictResult`, with the eval harness as the
decision function that produces `predictions.jsonl`. The gate — not the model — owns
`should_draft`: it can force a decline, never force a draft.

## Setup

1. Python 3.12+, then `pip install -r requirements.txt`
2. `cp .env.example .env` and add your `ANTHROPIC_API_KEY` — make targets source `.env`.

## Commands

- `make test` — full suite, no API key needed (150 tests; the 2 live smokes auto-skip)
- `make eval` — train-set report: tiered metrics, safety first (live API)
- `make predict-eval-set` — the graded run: writes `predictions.jsonl` (15 lines) and
  `run_metadata.json` at the repo root
- `python3 eval.py --split train --variant <name>` — run any registered prompt/model
  variant (see `PROMPT_VARIANTS` in `config.py`)
- `python3 eval.py --compare runs/<A> runs/<B>` — per-tier deltas on the intersection
  of commonly-scored tickets, safety-veto verdict first
- `python3 eval.py --split train --judge` — adds the calibrated binary LLM judge
  (dev-time only; never a pipeline call)

## Layout

Seven modules, one direction of flow: `config.py` (pinned models, constants, variant
registry) → `schema.py` (contracts; an invalid `Prediction` cannot be constructed) →
`classify.py` (LLM call 1, structured output) → `gate.py` (pure code, tighten-only) →
`draft.py` (LLM call 2, body only; code owns the sign-off) → `predict.py` (composition
+ per-stage fail-closed fallbacks) → `eval.py` (the only module that touches run
artifacts: N-run stability, request-hash cache, metrics, compare mode).

`docs/PLAN.md` is the implementation plan this repo was built from;
`docs/EXPERIMENTS.md` is the experiment log (prompt ablations, model swap, effort
probe). `runs/` (gitignored) holds the response cache and per-run artifacts — the
cache doubles as crash resume, and re-running with unchanged prompts costs $0.

## Reproducibility

Model output is not byte-deterministic (`claude-opus-4-8` exposes no temperature
knob), so a fresh run reproduces the report *structurally*, not numerically. Every run
writes `run_metadata.json` with the git SHA (+ dirty-tree flag), variant, token/cost
totals, error-fallback counts, and the `needs_review` list — internal signals live
there, never in `predictions.jsonl` (which carries exactly the 7 graded fields).

See `WRITEUP.md` for approach, results, failure modes, and next steps.
