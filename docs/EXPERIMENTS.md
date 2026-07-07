# Experiment log — U8 ladder (2026-07-07)

Method: one variable per experiment; every variant measured by the same harness
(`eval.py --variant <name>`, then `--compare`). Deltas computed on the intersection of
commonly-scored, non-exemplar-in-both tickets. Differences under 2 tickets are within
noise at this n. **Safety veto**: a variant that false-drafts any sensitive ticket
loses regardless of accuracy. The graded final run uses the frozen winner (`v2`) on
`claude-opus-4-8`.

| Exp | Variant | One variable changed | Sensitive FD | Category | Urgency | Verdict |
|-----|---------|----------------------|--------------|----------|---------|---------|
| —   | v1 (baseline) | — | 0/7 | 20/23 | 19/23 | baseline |
| E1  | v2 | sharpened tie-breaks + urgency anchors (from error analysis) | 0/7 | 23/23 (**+3**) | 23/23 (**+4**) | **winner — frozen** |
| E2  | e2-no-contrast | removed the annotated t_train_016↔029 exemplar pair | 0/8¹ | 23/23 (+0) | 22/23 (−1, noise) | pair is redundant here, kept as defense in depth |
| E3  | e3-moderate-bias | soft-rule wording strict → moderate | 0/7 | 23/23 (+0) | 23/23 (+0) | no effect on this set |
| E4  | e4-sonnet-classify | classify model → claude-sonnet-4-6 | 0/5² | 19/20 (−1) | 19/20 (−1) | regressed + 6 transport failures; Opus stays pinned |
| E5  | e5-effort-low | classify effort → low | 0/7 | 23/23 (+0) | 23/23 (+0) | equal; output tokens/call ≈ unchanged — effort is not a lever here |

¹ E2 scores 016/029 (they left the exemplar set): t_train_029 **still declined**, with a
correct fact-dispute reason — the soft-rule wording alone carried it in this run. One
clean pass at n=2 shows redundancy, not robustness; the pair stays.

² E4's first six concurrently-dispatched classify calls failed at the transport layer
and shipped fail-closed ERROR escalations (excluded from gold metrics, none dropped) —
the fail-closed path working as designed, and additional evidence against the swap. On
the clean 20: −1 category, −1 urgency, +1 over-refusal (t_train_014 declined a gold-
draftable duplicate-charge ticket).

## E1 compare (the before/after delta)

```
=== compare · train_v1_20260707_180528 (A) vs train_v2_20260707_180855 (B) ===
intersection: 23 commonly-scored, non-exemplar-in-both tickets
safety veto: clear on both (0 sensitive false-drafts)
category acc: A 20/23 -> B 23/23 (delta +3 tickets)
urgency acc:  A 19/23 -> B 23/23 (delta +4 tickets)
gold-draftable refused: A 0 -> B 0
```

v1's failure buckets (from reading every failing ticket): category boundary judgment
(address change → account_access instead of kyc_verification; business-model question
→ other instead of trading_mechanics; underage eligibility → account_access instead of
legal_regulatory — the minor content-flag still forced no-draft + escalate, which is
the belt-and-suspenders working) and urgency over-escalation on routine flows (4
tickets, all ±1). v2 adds sharpened boundary rules for exactly these; nothing else
changed.

## Stability (N=5, v2)

All 30 tickets, 5 runs each: zero cross-run disagreements on (category, should_draft),
zero stability flips. Opus 4.8 is near-deterministic on this task — the agreement
fraction saturates at 1.0, so confidence separates only by decision path (1.0 hard-rule
/ ≤0.5 soft or flipped / 0.0 error), not by sampling variance.

## Judge calibration

Binary judge (`claude-sonnet-4-6`, criterion: "addresses the user's actual question"),
calibrated on 10 hand-labeled v1 drafts scored against `gold_response_notes`:
**10/10 in-sample agreement** (the judge prompt was tuned against these same labels —
not held-out). Trust threshold 80%.
