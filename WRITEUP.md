# WRITEUP — THM-002 triage system

## Approach and key decisions

The expensive failure on a regulated platform is a confident wrong auto-draft, so the
system is built around a deterministic code gate that can force `should_draft=false`
regardless of what the model says. Two pinned `claude-opus-4-8` calls (classify, then
draft) sit on either side of it. The final decision is `llm_proposal AND
no_hard_trigger`, and the gate only tightens, so a model judgment decline survives.
The gate fires two ways: sensitive categories, and three category-independent content
flags (minor, self-harm, active fraud) that hold even when classification is wrong —
on t_train_012 the classifier missed the category and the minor flag still forced a
decline. Every failure fails closed: classify errors escalate, draft errors decline.

The build is small: seven flat modules, a pure `predict()`, no framework or agent
loop. The eval harness runs `predict()` five times per ticket with a one-directional
draft→no-draft stability rule and full-request caching. Confidence is a
routing-safety estimate, not a calibrated probability: 1.0 for hard-rule declines,
cross-run agreement for drafts, ≤0.5 for soft declines, 0.0 for errors. Every prompt
change went through a one-variable-per-experiment ladder (E1–E5,
`docs/EXPERIMENTS.md`) under a safety veto — any variant that false-drafts a
sensitive ticket loses regardless of accuracy — and the winner (v2) was frozen before
the graded run.

## What the evals showed

Numbers come from the 23 train tickets outside the frozen few-shot set, and I
iterated against them, so they overstate hidden-set performance: they demonstrate the
mechanism, not proven safety.

| Metric | Result | Notes |
|---|---|---|
| Sensitive false-drafts | 0/7 | hard-rule tickets also covered by API-free unit tests |
| Escalate recall | 6/6 | over-refusal 0% |
| Category / urgency accuracy | 20/23 → 23/23, 19/23 → 23/23 | one error-analysis pass (E1) |
| Stability (5 runs × 30 tickets) | 0 decision flips | near-deterministic |
| Draft judge | 88% relevance, 81% tone | Sonnet, 10/10 in-sample calibration |
| Final eval run | 15/15 schema-valid, 0 errors | 7 declines, each hand-audited |
| Cost | ~$0.27/train pass | $1.10 graded run, ~$4 total |

An always-draft baseline scores 70% on the draft decision while false-drafting all 7
sensitive tickets — accuracy alone is the wrong headline.

## Where it fails and why

- The single point of failure is the classifier's reading of the ticket. The gate is
  deterministic, but it only acts on what classification hands it. t_eval_005 says
  just "shut it all down. take it all. I'm tired" — no gambling words at all. The
  model read distress and the gate declined; a model reading a routine closure
  request would have sailed a draft through, and nothing downstream catches that.
  Five runs per ticket add no margin here, because the runs almost never disagree.
- The soft rules are held up by prompt wording alone. "Don't confirm a user's claim
  that our number is wrong" works because one instruction says to decline; removing
  the worked example that teaches it (E2) changed nothing — which means nothing else
  stands behind that sentence.
- Small numbers: 23 scored tickets that I also tuned against, so one flipped ticket
  moves any percentage ~4 points, and tiny-class F1 is suppressed rather than quoted.
- Two judgment calls could reasonably go the other way: high instead of escalate on
  calm sensitive tickets (t_eval_003/013), and human handoffs instead of hedged
  drafts on settlement-spec questions (t_eval_009/014) — slower but safer, and
  over-refusal still measured 0%.
- Minor: tone-by-tenure is an untuned heuristic; one exemplar draft fails my
  ticket-specificity check.

## What I'd build next

In production the leverage is data, not architecture. The system is defer-biased —
near no-draft by default — because 23 labels can't justify looser. Every human
resolution of a decline is a free gold label, so I'd build an observability pipeline
that logs model decision against human outcome, samples disagreements for review, and
grows the eval set continuously from real interactions — letting the draft gate
loosen class by class and the urgency and draft/no-draft confidence signals calibrate
against real outcomes. That pipeline needs its own design: what gets sampled, at what
rate per category, and flags for continual tweaking without a full re-eval. I'd also
invest in the drafting side: de-slopping drafts so they read on-brand for Novig
rather than generic LLM support prose. Already measured: the Sonnet classify swap
regressed accuracy and reliability (E4, shelved); low-effort classification matched
full accuracy (E5), the first cost lever at scale.
