# WRITEUP — THM-002 triage system

## Approach and key decisions

The expensive failure on a regulated platform is a confident wrong auto-draft, so I
built the system around a deterministic code gate that can set `should_draft=false`
no matter what the model says. Two pinned `claude-opus-4-8` calls (classify, then
draft) sit on either side of that gate. The final draft decision is computed in code
as `llm_proposal AND no_hard_trigger`, and the gate only tightens. That one-way rule
lets a judgment decline survive, like a user disputing a market grade.

Hard rules are enforced two ways: sensitive categories trigger the gate, and three
category-independent content flags (a minor involved, self-harm, active fraud)
trigger it even when classification goes wrong. That redundancy earned its keep on
t_train_012, where the classifier called the category wrong and the minor flag still
forced a decline and an escalation. Failures fail closed at every stage: a classify
failure becomes an escalation for human review, and a draft failure keeps its valid
classification and declines.

I kept the build small: seven flat modules and a pure `predict()`, with no framework,
retrieval layer, or agent loop. The eval harness is the actual decision function: it
runs `predict()` five times per ticket, applies a one-directional draft-to-no-draft
stability rule, and caches responses keyed on the full rendered request. Confidence
here means: how stable and unambiguous is this triage decision, and how safe would it
be to auto-route the draft with only light human review? It is a routing-safety
estimate rather than a calibrated probability of correctness. Hard-rule declines get
1.0, drafts get the cross-run agreement fraction, soft-rule declines are capped at
0.5, and errors get 0.0.

Every prompt change went through a one-variable-at-a-time experiment ladder (E1–E5,
`docs/EXPERIMENTS.md`), all variants measured by the same harness under a safety
veto: any variant that false-drafts a sensitive ticket loses regardless of accuracy.
The winning variant (v2) was frozen before the graded run.

## What the evals showed

Gold-scored numbers come from the 23 train tickets outside the frozen few-shot set
(eval labels are hidden), and I iterated against them, so they overstate what the
hidden set will show. A clean sheet on 23 tuned-against tickets demonstrates the
mechanism working; it does not prove safety.

| Metric | Result | Notes |
|---|---|---|
| Sensitive false-drafts | 0/7 | 8 hard-rule tickets also covered by API-free gate unit tests; 9th gold decline (t_train_029) is an exemplar, no clean measurement |
| Escalate recall | 6/6 | |
| Over-refusal | 0% | no gold-draftable ticket declined |
| Category accuracy | 20/23 → 23/23 | one error-analysis pass (E1): tie-breaks + urgency anchors |
| Urgency accuracy | 19/23 → 23/23 | no prediction below its gold value |
| Stability (5 runs × 30 tickets) | 0 decision flips | model is near-deterministic on this task |
| Judge pass rate | 88% relevance, 81% tone | Sonnet judge, 10/10 in-sample agreement with hand labels |
| Final eval run | 15/15 schema-valid | 7 declines, each hand-audited; 0 error fallbacks |
| Cost | ~$0.27 / train pass | $1.10 graded run, ~$4 total dev spend |

An always-draft baseline scores 70% on the draft decision while false-drafting all 7
sensitive tickets; accuracy alone is the wrong headline.

## Where it fails and why

- Every reported number moves about 4 points on a single ticket of noise. Per-class
  F1 for classes with two or fewer examples is suppressed as unstable.
- Soft-rule judgment is the weakest layer. Fact-dispute declines depend on prompt
  wording, and the exemplar ablation showed the annotated contrast pair is currently
  redundant, which also means no second mechanism guards that behavior.
- The distress catch on t_eval_005 ("i'm done... take it all") came from model-read
  flags. A misread would defeat the gate, and cross-run voting adds little redundancy
  because runs never disagree in practice.
- High versus escalate on calm sensitive tickets (t_eval_003, t_eval_013) is genuine
  judgment; a grader could reasonably land elsewhere.
- The defer-biased soft rules send answerable spec questions (t_eval_009, t_eval_014)
  to humans. I accepted slower answers there; over-refusal on gold-draftable tickets
  measured 0%.
- Tone-by-tenure is an untuned three-bucket heuristic, and one exemplar draft still
  fails my ticket-specificity check.

## What I'd build next

In production the highest-leverage work is data, not architecture. The system is
deliberately defer-biased — close to no-draft by default — because 23 clean labels
can't justify anything looser. Every human resolution of a declined or escalated
ticket is a free gold label, so I'd build an observability suite that logs model
decision against human outcome and grows the eval set continuously from real user
interactions: active-learning sampling on disagreements, a review queue consuming the
`needs_review` list from run metadata, and held-out judge calibration once labels
support it. As that set grows, the draft gate can be loosened class by class, and the
two under-developed confidence signals — urgency confidence and draft/no-draft
confidence — can be calibrated against real outcomes instead of cross-run agreement.
The pipeline itself needs design work too: which tickets get sampled for review, at
what rate per category, and flags that allow continual prompt and rule tweaks without
a full re-eval. Two steps already carry measurements: the Sonnet classify swap
regressed accuracy and reliability (E4), so the cheap-classify split stays shelved,
and low-effort classification matched full accuracy (E5), the first cost lever at
scale.
