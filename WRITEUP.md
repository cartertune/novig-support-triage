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

## What the evals showed

Gold-scored numbers come from the 23 train tickets outside the frozen few-shot set
(eval labels are hidden), and I iterated against them, so they overstate what the
hidden set will show. The headline: 0 sensitive false-drafts out
of the 7 gold no-draft tickets in the scored slice, with the 8 hard-rule tickets also
covered by API-free gate unit tests. The ninth gold decline (t_train_029) is a
few-shot exemplar and has no uncontaminated measurement. Escalate recall was 6/6,
over-refusal 0%, and no urgency prediction landed below its gold value. One
error-analysis pass (read every failing ticket, then add category tie-breaks and
urgency anchors to the prompt) moved category accuracy from 20/23 to 23/23 and
urgency from 19/23 to 23/23 with safety unchanged. A clean sheet on 23
tuned-against tickets demonstrates the mechanism working; it does not prove safety.
Five stability runs produced zero decision flips, so the model is near-deterministic
on this task. A calibrated judge (Sonnet, 10/10 agreement with my 10 hand labels,
measured in-sample) passed 88% of drafts on relevance and 81% on tone. The final eval
run produced 15/15 schema-valid rows with 7 declines, each one hand-audited, and zero
error fallbacks. An always-draft baseline scores 70% on the draft decision while
false-drafting all 7 sensitive tickets; accuracy alone is the wrong headline. Costs
ran about $0.27 per full train pass, $1.10 for the graded run, and roughly $4 of
development spend total.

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

More labels first, using active learning on model-human disagreements. Then a real
review queue that consumes the `needs_review` list from run metadata, and held-out
judge calibration once the label count supports it. Two next steps already carry
measurements: the Sonnet classify swap regressed accuracy and reliability (E4), so
the cheap-classify split stays shelved, and low-effort classification matched full
accuracy (E5), making it the first cost lever at scale. Nothing was cut from the plan.
