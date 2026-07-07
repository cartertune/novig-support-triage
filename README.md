# novig-triage — THM-002 LLM support-ticket triage

Two LLM calls (classify → draft) around a deterministic safety gate, behind a pure
`predict(ticket) -> Prediction`, with the eval harness as the decision function that
produces `predictions.jsonl`.

## Setup

1. Python 3.12+, then `pip install -r requirements.txt`
2. `cp .env.example .env` and add your `ANTHROPIC_API_KEY` — make targets source `.env`.

## Commands

- `make test` — full test suite (no API key needed; live smokes auto-skip without one)
- `make eval` — train-set report (tiered metrics; live API)
- `make predict-eval-set` — produce `predictions.jsonl` for the 15 eval tickets

Note: model output is not byte-deterministic (`claude-opus-4-8` exposes no temperature
knob), so a fresh run reproduces the report structurally, not numerically.

See `docs/PLAN.md` for the build plan and `WRITEUP.md` for results.
