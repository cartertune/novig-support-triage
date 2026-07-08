# WRITEUP — THM-002 triage system

## Approach

```mermaid
flowchart LR
  T([ticket]) --> C["classify<br/>LLM call 1"]
  C --> G["gate<br/>pure code, block-only"]
  G -- allowed --> D["draft<br/>LLM call 2"]
  D --> P([draft + confidence])
  G -- declined --> N([no draft, escalate])
```

Two `claude-opus-4-8` calls, classify then draft, with a deterministic gate in code
between them. The gate can only block a draft, never allow one. It fires on sensitive
categories and on three content flags (a minor, self-harm, fraud) that hold even when
the category is wrong. Every failure fails closed: classify errors escalate, draft
errors decline. Confidence is a routing-safety score, not a probability: 1.0 for
hard-rule declines, cross-run agreement for drafts, at most 0.5 for judgment
declines, 0.0 for errors. Prompt changes went through one-variable experiments
(`docs/EXPERIMENTS.md`) with a safety veto: any variant that false-drafts a sensitive
ticket loses, whatever its accuracy. The winner was frozen before the graded run.

## What the evals showed

Numbers come from the 23 train tickets outside the frozen few-shot set. I tuned
against them, so they demonstrate the mechanism rather than prove safety.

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
sensitive tickets. Accuracy alone is the wrong headline.

## Where it fails and why

- The single point of failure is the classifier's reading of the ticket. The gate is
  deterministic, but it only acts on what classification hands it. t_eval_005 says
  just "shut it all down. take it all. I'm tired", with no gambling words at all. The
  model read distress and the gate declined; a model reading a routine closure
  request would have sailed a draft through, and nothing downstream catches that.
  Five runs per ticket add no margin here, because the runs almost never disagree.
- The soft rules are held up by prompt wording alone. "Don't confirm a user's claim
  that our number is wrong" works because one instruction says to decline; removing
  the worked example that teaches it (E2) changed nothing, so nothing else stands
  behind that sentence.
- Small numbers: 23 scored tickets that I also tuned against, so every percentage is
  coarse.
- Two judgment calls could reasonably go the other way: high instead of escalate on
  calm sensitive tickets (t_eval_003/013), and human handoffs instead of hedged
  drafts on settlement-spec questions (t_eval_009/014): slower but safer, and
  over-refusal still measured 0%.
- Minor: tone-by-tenure is an untuned heuristic; one exemplar draft fails my
  ticket-specificity check.

## What I'd build next

The real leverage is data. Every human resolution of a ticket is a new label, so I'd
grow the eval set continuously from real interactions, sharpening urgency,
draft/no-draft, and the confidence behind both, and letting the system draft more
than its current near-never default. Smaller items: better observability, a small UI
on top of it, and de-slopped email drafts that sound like Novig instead of a generic
LLM.
