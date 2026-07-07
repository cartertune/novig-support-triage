# WRITEUP — THM-002 triage system

## Approach & key decisions

The dominant cost is a confident wrong auto-draft on a regulated platform, so the
system is built safety-first: a deterministic code gate that can force
`should_draft=false` regardless of what the LLM says. Two pinned `claude-opus-4-8`
calls (classify → draft) wrap that gate; `should_draft` is never a final LLM output —
the gate combines `llm_proposal AND no_hard_trigger`, so it can force a decline but
never a draft, which is how soft-rule judgment declines survive. Hard rules live twice:
sensitive categories, plus category-independent content flags (minor / self-harm /
active fraud) as insurance against misclassification — on train ticket t_train_012 the
classifier missed `legal_regulatory` but the minor flag still forced decline + escalate.
Every failure fails closed (classify failure → escalate for human review; draft failure
keeps its classification and declines). No frameworks, no RAG, no agent loop: 7 flat
modules, a pure `predict()`, and an eval harness that is itself the decision function
(N=5 runs, one-directional draft→no-draft stability flip, response cache keyed on the
full rendered request). **Confidence** is defined as: "Confidence is our estimate of
how stable and unambiguous the triage decision is — not a calibrated probability that
the answer is correct. Concretely: how safe is it to auto-route this ticket's draft
with only light human review?" Wiring: 1.0 hard-rule, cross-run agreement for drafts,
≤0.5 soft-rule, 0.0 error.

## What the evals showed

All gold-scored numbers come from the 23 non-exemplar train tickets (7 of 30 are
frozen few-shot exemplars) because eval labels are hidden — train metrics are an
optimistic upper bound, not an eval estimate. Headline: **sensitive false-drafts 0/7**
(n=7; count, not a percentage), with the 8 hard-rule gold tickets also covered 8/8 by
API-free gate unit tests; the lone soft-rule gold decline (t_train_029) is an exemplar
and has no uncontaminated measurement. Escalate recall 6/6, over-refusal 0%, no
below-diagonal urgency confusion. One error-analysis iteration (v1→v2: sharpened
category tie-breaks + urgency anchors) moved category 20/23→23/23 and urgency
19/23→23/23 with safety flat — a clean sheet that is a small-sample, iterated-against
artifact, not proof of safety. Five stability runs produced zero decision flips (the
model is near-deterministic here). The calibrated judge (Sonnet, 10/10 in-sample
agreement) passed 88% of drafts on relevance, 81% on tone — proxies. Final eval run:
15/15 schema-valid, 7/15 declines (every one hand-audited), zero error fallbacks.
Baselines: always-draft scores 70% on the draft decision while false-drafting 7/7
sensitive tickets. Cost: ~$0.27 per full train pass, ~$1.10 for the graded N=5 eval
run, ~$4 total development spend.

## Where it fails & why

- Every number is ±1 ticket ≈ 4% noise; per-class F1 for n≤2 classes is suppressed as
  unstable rather than reported as fake precision.
- Soft-rule judgment is the least reliable layer: fact-dispute declines lean on prompt
  wording, and the E2 ablation shows the exemplar contrast pair is redundant today —
  which also means nothing independently guards that behavior.
- Semantic distress (t_eval_005 "i'm done… take it all") was caught, but by LLM-read
  flags; a classifier misread would defeat the gate, and the stability flip adds no
  redundancy in practice because runs never disagree.
- high vs. escalate on calm sensitive tickets (t_eval_003, t_eval_013) is judgment a
  grader may score differently.
- The decline-biased soft rules route answerable policy questions (t_eval_009/014) to
  humans — accepted cost, slower answers; over-refusal on gold-draftables is 0%.
- Tone-by-tenure is an untuned three-bucket heuristic; one exemplar draft still fails
  the ticket-specificity check.

## What I'd build next

Expand labels with active learning on model↔human disagreements; a real review queue
consuming `needs_review` from run metadata; held-out judge calibration once n supports
it. The measured next steps: E4 showed a Sonnet classify swap regresses (−1/−1, +1
refusal, 6 transport fallbacks), so the cheap-classify split stays unjustified; E5
showed effort-low is accuracy-neutral here, making it the first cost lever at scale.
Nothing was cut from the plan.
