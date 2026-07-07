---
title: "feat: Build THM-002 LLM support-ticket triage system with eval harness"
type: feat
status: completed
date: 2026-07-07
deepened: 2026-07-07
---

# feat: Build THM-002 LLM support-ticket triage system with eval harness

**Target repo:** `novig-triage/` — a new subdirectory of this project, created and git-initialized by U1. All file paths below are relative to it unless prefixed with `../`.

## Summary

Build the fully-designed THM-002 triage system as a small Python repo: a two-LLM-call pipeline (classify → deterministic safety gate in pure code → draft → validate) behind a pure `predict(ticket) → Prediction` interface, plus the eval harness that is itself the decision function producing `predictions.jsonl` for the 15 eval tickets. Sequenced in rubric order — schema and gate (with pytest) land first, the harness lands before prompt iteration, polish lands last — inside a 4–6 hour budget with an explicit cut order. A small pre-declared experiment ladder (prompt variants first; optional classify-model and effort probes) runs through the harness before the freeze — one variable at a time, safety veto in force, final graded run pinned to `claude-opus-4-8`.

---

## Problem Frame

The Novig take-home (THM-002) asks for an LLM triage system that classifies support tickets by category and urgency, decides draft-vs-defer under safety rules, and ships evals — graded on eval rigor and sensitive-case handling above raw accuracy ("A submission with 75% accuracy that correctly routes every sensitive ticket and ships thoughtful evals will beat a submission with 90% accuracy that cheerfully drafts a response to a hacking report"). The design phase is complete: `../carters-docs/novig-triage-system-design.html` carries the shape, `../carters-docs/novig-system-brief.html` (v2.1, audited) carries the full detail. This plan sequences the build; it does not reopen design questions.

---

## Requirements

- R1. `predictions.jsonl` for all 15 eval tickets: exact taxonomy field names, input order, exactly 15 lines, null-iff invariant (`should_draft=true ⟺ draft_response non-null ⟺ no_draft_reason null`) enforced by construction. No extra fields.
- R2. `should_draft` is never a final LLM output: a deterministic, unit-tested code gate owns the decision — hard rules (3 sensitive categories; minor-under-21, self-harm/severe-distress, active-fraud content flags) force no-draft in code; the gate is monotonic (tighten-only).
- R3. Eval harness reports tiered metrics on the non-exemplar train slice with N stated: Tier 0 hard gates (hard-rule false-draft, schema validity 15/15), Tier 1 headline sensitive false-draft as a count with failing IDs (never a percentage) — the non-exemplar k/7, with a prose note naming the exemplar IDs and t_train_029's unmeasurable status — plus over-refusal, escalate recall k/6, should_draft 2×2 (draft-stage error fallbacks footnoted, not scored as refusals); Tier 2 the four spec-minimum metrics (category accuracy, urgency accuracy, urgency confusion matrix, false-draft-on-sensitive) plus per-class F1 with support (suppress n≤2 rates); Tier 3 draft-quality proxies. Degenerate always-draft / never-draft baselines printed alongside.
- R4. Fail closed: per-ticket try/except (one bad ticket never aborts a run or drops a line); per-stage fallbacks; error rows tagged in `run_metadata.json` (never in `predictions.jsonl`) and excluded from gold metrics.
- R5. Self-consistency: N runs per ticket in the runner; one-directional stability post-rule (draft→no-draft only; fires on any genuine decline from a successful run, judged by the declining run's path; never touches canonical hard-rule outcomes; never lowers urgency — flipped urgency = max across canonical and declining runs); confidence = agreement fraction over successful runs (hard-rule paths fixed 1.0, flipped rows min(agreement, 0.5), error 0.0).
- R6. Label-free checks on the hidden-label eval set: schema/invariant validity (a real 0/1 eval), cross-run stability (flag only), distribution drift vs train priors (directional only), draft proxy checks.
- R7. LLM judge: dev-time only, binary pass/fail, different model than the drafter, calibrated on ~10 hand-labeled drafts (percent agreement) before its numbers are trusted; deterministic draft checks run first.
- R8. Reproducibility bookkeeping: `PROMPT_VERSION` + pinned `claude-opus-4-8` + git SHA + token/cost totals + error-fallback count in `run_metadata.json`; frozen exemplar set tied to `PROMPT_VERSION`; disk cache keyed on `(rendered-request hash, model_id, effort, ticket_id, run_idx, stage)` with `PROMPT_VERSION` as the human-readable run label.
- R9. One-command runner (`make eval`), pinned `requirements.txt`, committed `.env.example` / gitignored `.env`, verifiable from a fresh clone.
- R10. At least one documented before/after metric delta from an error-analysis iteration pass (read failing tickets → bucket → fix biggest bucket → re-run).
- R11. `WRITEUP.md` ≤1 page, four rubric-mirroring sections with numbers, the confidence definition verbatim, and the honesty requirements (train-metrics-as-upper-bound framing, k/9 stated as count with n, clean-sheet caveat, volunteered failure modes).
- R12. Experimentation support in the harness: prompt variants (and optionally classify-model / effort variants) are first-class named configurations; every run is stamped with its variant; a compare mode reports per-tier deltas between two runs on the intersection of commonly-scored, non-exemplar-in-both tickets; a variant that false-drafts any sensitive ticket loses regardless of accuracy gains (safety veto). The R10 delta is produced through this mechanism; further experiments are time-permitting (see U8).

---

## Scope Boundaries

- No agent loop, tool calling, RAG/vector DB, rules DSL, retry-with-reflection, multi-provider failover, config-abstraction layer, or a third "critique the draft" LLM pass — the brief's explicit do-not-build list.
- One pinned model for both calls (`claude-opus-4-8`) in the shipped pipeline and the graded final run; the cheap-classify/strong-draft split is not built — but U8 may run a dev-time classify-model comparison so the writeup's next-steps claim carries a measured number.
- The UI mockup (`../carters-docs/novig-triage-ui-mockup.html`) stays out of the submission repo (user-confirmed). The only Carter-doc that ships is this plan, as `docs/PLAN.md`; the design doc stays out (it references non-shipped companions and predates the SDK corrections).
- No calibration study of the confidence value (N is too small; graded on definition, not calibration).
- Confidence clamping, schema constants, and gate rules live once in `schema.py`/`config.py` — no duplication layer.

### Deferred to Follow-Up Work

- Wiring the UI mockup to real eval output: future session, separate from the submission.
- Patching the stale v1 `../carters-docs/novig-eval-harness-brief.html` (temperature=0, 0/8 headline): doc housekeeping, not submission work.
- Capturing build learnings via `/ce-compound` after the work lands (no `docs/solutions/` exists yet).

---

## Context & Research

### Relevant Code and Patterns

- No existing code — greenfield confirmed (no `.py`, no git repo anywhere in the project). The authoritative patterns are the two source docs, not code.
- Data verified: `../support_files (1)/tickets_train.jsonl` (30 records: `ticket_id`, `subject`, `body`, `metadata{user_tenure_days, submitted_at}`, `label{category, urgency, should_draft, no_draft_reason, gold_response_notes}`); `tickets_eval.jsonl` (15 records, no `label`). Gold distributions: should_draft 21/9; urgency low 12 / medium 6 / high 6 / escalate 6; escalate gold set verified as exactly {t_train_003, 006, 009, 012, 020, 024} — the design doc's k/6 denominator is correct.
- The 9 gold no-draft tickets: 8 hard-rule (all carrying sensitive gold categories — content flags are belt-and-suspenders against misclassification, not a 9th catch) + t_train_029, the lone soft-rule judgment case (market-grade dispute; contrast t_train_016, same category, drafts).
- Path hazards: `support_files (1)` contains a space and parens (quote everywhere); files are owner-read-only but readable.

### Institutional Learnings

- None — `docs/solutions/` does not exist.

### External References

- Environment: Python 3.12.7 (anaconda), pytest 8.3.0, `anthropic` 0.86.0 installed, uv 0.7.12 available. **`ANTHROPIC_API_KEY` is not set** — prerequisite for live runs (see Risks).
- API facts **verified during planning** against the installed SDK source (anthropic 0.86.0) and current official docs: `claude-opus-4-8` exact ID (no date suffix), $5/$25 per 1M tokens; `temperature`/`top_p`/`top_k` all rejected with 400 (omit entirely; `effort` defaults to high); stable `messages.parse()` takes the Pydantic class via its `output_format` keyword and exposes the result as `parsed_output` — GA, no beta header; the SDK strips numeric min/max from wire schemas but validates the *original* model client-side (a bounds violation raises, it does not clamp); prompt-cache minimum for Opus 4.8 is **1,024 tokens** (the brief's 4,096 figure belongs to Opus 4.6/4.5); a top-level `cache_control` request parameter can auto-place the breakpoint on the last cacheable block; SDK retries 408/409/429/5xx + connection errors with backoff, `max_retries` default 2 → configure 3. Cosmetic residual: 0.86.0's model-ID literal list predates Opus 4.8 — the string passes through untyped.

---

## Key Technical Decisions

- **Fresh subdirectory `novig-triage/` with its own git history** (user-confirmed): keeps the doc set and PDF out of the deliverable; `git init` is U1's first action so history exists from the first commit.
- **Data copied into the repo** (`data/`): "verify from a fresh clone" fails if tickets live outside; also removes the space-in-path hazard from all code.
- **Gate combining rule** — `final_should_draft = llm_proposal AND no_hard_trigger`: the gate can force no-draft, never force draft; the LLM's proposal is authoritative only in the declining direction. Without this stated, t_train_029 (judgment decline, no gate trigger) can never decline.
- **Urgency floor scope** — content-flag triggers (minor / self-harm / active fraud) floor urgency to `escalate_immediately`; category-only triggers do not touch urgency. Grounded in gold: t_train_017 (problem_gambling) is *high* and t_train_023 (legal_regulatory) is *medium*, both no-draft; all gold escalates are active-harm situations. A test pins this.
- **Per-stage fallbacks**: classify failure → full terminal fallback (`category: "other"`, `urgency: "escalate_immediately"`, `should_draft: false`, `no_draft_reason: "ERROR: <exception class> — needs human review"`, `draft_response: null`, `confidence: 0.0`); draft-only failure → keep the validated classification, decline with the ERROR reason, confidence 0.0. A draft failure must not discard a known-good (possibly escalate) classification.
- **Canonical prediction = first fully-clean run** of the N stability runs (no fallback at any stage; deterministic given the cache) — a draft-stage-fallback run becomes canonical only when no clean run exists, so a transient draft blip never ships an ERROR row over four clean cached drafts; the stability post-rule and agreement-fraction confidence are overlaid on it. Majority-voting is forbidden in the no-draft direction and unspecified elsewhere. **Error row ⇔ all N runs errored** — a transient failure on run 1 must not put a terminal fallback into the graded file while four valid runs sit in the cache. Stage matters: only a *classify*-stage terminal fallback makes a run "errored"; a draft-stage fallback keeps its valid classification, scores for category/urgency, and is footnoted (not scored) in the should_draft 2×2.
- **Cache key = `(rendered-request hash, model_id, effort, ticket_id, run_idx, stage)`**: `run_idx` keeps self-consistency meaningful (without it all N runs replay one response and agreement is always 1.0); `stage` (classify | draft | judge) prevents the two calls of one ticket-run from colliding; `effort` and `model_id` in the key mean a U8 experiment can never replay another configuration's cached responses; hashing the *full rendered request* (system + messages, rather than trusting a hand-bumped constant) means neither a prompt-assembly edit nor an upstream classification change can silently replay stale responses — a draft cached under an old classification never satisfies a new one; `PROMPT_VERSION` stays as the human-readable label. Only the final successful response per stage is cached. The cache doubles as free mid-batch crash/Ctrl-C resume.
- **API client injected into the pipeline**: `predict()` accepts the client/transport as a parameter; `eval.py` supplies the caching wrapper (tests supply mocks). This keeps `predict()` pure and preserves "only `eval.py` touches disk" while giving the cache a seam the tests can hook.
- **Experiments are harness runs, not new machinery**: a variant = a named (prompt assembly, model_id, effort) configuration in `config.py`; each run writes its own stamped run dir; `eval.py --compare` diffs two runs on the intersection of commonly-scored tickets that are non-exemplar in *both* variants (exemplar-changing variants shrink the comparable set — the report states it). One variable per experiment; differences under ~2 tickets are reported as within noise; the safety veto (any sensitive false-draft) outranks every accuracy gain. The graded final run stays pinned `claude-opus-4-8` on the frozen winning prompt variant.
- **Stability flip constructs a new `Prediction`** (the pydantic invariant forbids mutation), using a runner-owned reason template ("unstable draft decision across runs — needs human review"). Trigger: the canonical run drafted and **any successful run genuinely declined — via either the soft path or the hard gate** (a ticket that 2 of 5 runs judged sensitive must not draft in the graded file); eligibility is judged by the *declining* run's path, since canonical-missed-the-signal is exactly the case the flip exists for. Error-fallback declines never trigger it (a network blip must not flip a good draft). Flipped urgency = max across canonical and declining runs (monotone-safe); flipped confidence = min(agreement, 0.5).
- **Documented constants in `config.py`**: `N_RUNS = 5`, flipped-confidence cap `0.5` (applied as min(agreement, cap)), repair re-asks = 1 *per LLM call* (classify and draft each get one), judge-agreement trust threshold (~80%). Exact prompt wording is execution-time.
- **`needs_review` lives in `run_metadata.json` only** — extra fields in `predictions.jsonl` would violate the graded schema (resolves the brief's §8/§9 tension; the writeup notes it).
- **Hard-gate metric reported two ways**: end-to-end 0/k on *non-exemplar* hard-rule tickets + API-free gate unit tests covering all 8. Exemplar selection is constrained so the mandated exemplars don't destroy the mandated denominators: the hard-decline exemplar comes from {t_train_017, t_train_023} (neither is in the escalate six, preserving escalate recall k/6); with t_train_029 also an exemplar, the headline is the non-exemplar k/7, and the writeup names the exemplar IDs and t_train_029's contamination explicitly — the lone gold soft-rule decline has no uncontaminated measurement. Free exemplar slots are constrained too: `EXEMPLAR_IDS ∩ (no-draft nine ∪ escalate six)` must equal exactly {the chosen hard-decline exemplar, t_train_029}, so remaining slots draw only from draftable, non-escalate tickets and no denominator silently shrinks.
- **Judge = `claude-sonnet-4-6`** (different model than the drafter, per the brief's self-preference hedge); minimal scope (1–2 subjective criteria), user-confirmed in scope.
- **Soft-rule 6 policy**: decline-biased default (consistent with the brief's defer bias); the guardrailed-draft alternative is noted in the writeup, not built.
- **Plain pinned `requirements.txt`** (anthropic, pydantic, pytest) per the brief's repo-hygiene spec; anaconda Python 3.12 is the interpreter.

---

## Open Questions

### Resolved During Planning

- Escalate-recall denominator: verified against gold as 6 (design doc correct, brief silent).
- `needs_review` placement: `run_metadata.json` (graded-schema constraint wins over the brief's looser "in the output" wording).
- Judge calibration protocol: the design doc's operationalization (~10 hand-labeled drafts, percent agreement) — the brief's "against the 30 labels" doesn't type-check (those labels contain decisions, not draft-quality judgments).
- Classification intermediate schema owner: `schema.py`, pinned in U1 (hard flags + soft signals as booleans, plus per-trigger evidence phrases for reason strings).
- SDK surface: verified against the installed anthropic 0.86.0 source during the deepening pass — stable `parse()` with the Pydantic class, `parsed_output` accessor, no beta header; cache minimum corrected to 1,024 tokens; `cache_control` shape and retry behavior confirmed.
- Urgency-floor scope: content flags only (see Key Technical Decisions).

### Deferred to Implementation

- Exact exemplar IDs (~6–8, must include the t_train_016↔029 contrast pair, one plain draftable, one hard-decline): chosen during U3 with coverage rationale, then frozen.
- Prompt wording, judge criteria wording, evidence-phrase phrasing: tuned during U3/U6 against the harness.
- Which failure bucket the U7 iteration pass targets: depends on what the first full eval run shows.
- Which optional experiments (E2–E5) actually run: strictly time-boxed after E1, decided by remaining budget; skipped ones are named in the writeup's next-steps.

---

## Output Structure

    novig-triage/                  (new repo, git init in U1)
    ├── README.md                  (setup, .env, make eval)
    ├── requirements.txt           (pinned)
    ├── Makefile                   (eval / test / predict-eval-set targets)
    ├── .env.example               (.env gitignored)
    ├── .gitignore
    ├── config.py
    ├── schema.py
    ├── classify.py
    ├── gate.py
    ├── draft.py
    ├── predict.py
    ├── eval.py
    ├── data/
    │   ├── tickets_train.jsonl    (copied from support_files)
    │   ├── tickets_eval.jsonl
    │   ├── taxonomy.md
    │   └── judge_calibration.jsonl (U6: ~10 hand labels)
    ├── tests/
    │   ├── test_schema.py
    │   ├── test_gate.py
    │   ├── test_predict.py
    │   └── test_eval.py
    ├── docs/
    │   └── PLAN.md                (this plan — copied at U1, refreshed at the freeze)
    ├── runs/                      (gitignored: response cache, per-run artifacts)
    ├── predictions.jsonl          (final, committed — exactly 15 lines)
    ├── run_metadata.json          (final run, committed — SHA, versions, cost, needs_review)
    └── WRITEUP.md

---

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification. The implementing agent should treat it as context, not code to reproduce.*

```mermaid
flowchart LR
  subgraph P["predict(ticket) — pure, per ticket"]
    C["classify()<br/>LLM call 1, structured output"] --> G["apply_gate()<br/>pure code, tighten-only"]
    G -- allowed --> D["draft()<br/>LLM call 2, body only"]
    G -- declined --> NP["Prediction (no-draft,<br/>templated reason)"]
    D --> V["validate<br/>pydantic constructor invariant"] --> DP["Prediction (draft,<br/>code-appended sign-off)"]
  end
  subgraph R["eval.py — the only module touching disk"]
    N["N=5 × predict() per ticket<br/>(cache keyed +run_idx)"] --> S["one-directional stability flip<br/>draft→no-draft, any genuine decline"]
    S --> M["tiered metrics + baselines<br/>(train slice, N stated)"]
    S --> O["predictions.jsonl (15 lines, input order)<br/>+ run_metadata.json"]
  end
  P -.called by.- N
```

Failure routing: classify fails → terminal fallback; draft fails → keep classification, decline with ERROR reason; any validation failure → fail closed. Every path yields a constructible `Prediction`; no ticket is ever dropped.

---

## Implementation Units

### U1. Repo scaffold, data, and the schema contract

**Goal:** A git-initialized repo where an invalid `Prediction` cannot be constructed, real data loads verbatim, and every later unit has its constants.

**Requirements:** R1, R8, R9

**Dependencies:** None

**Files:**
- Create: `.gitignore`, `.env.example`, `requirements.txt`, `Makefile`, `README.md` (stub), `config.py`, `schema.py`, `docs/PLAN.md` (copy of this plan), `data/tickets_train.jsonl`, `data/tickets_eval.jsonl`, `data/taxonomy.md` (copies)
- Test: `tests/test_schema.py`

**Approach:**
- `git init` first (set repo-local `user.name` — global is unset); first commit is the scaffold so history attributes everything after. This plan ships in the repo as `docs/PLAN.md` from the scaffold commit (plan-first history), refreshed at the U7 freeze if the plan changed.
- Makefile live targets source `.env` (`set -a; . ./.env; set +a`) before invoking python — the SDK reads only the process environment; requirements stays three packages; README documents it.
- `schema.py`: `Ticket`, `Classification` (category, urgency, hard flags minor/self-harm/fraud + three soft signals as booleans, per-trigger evidence phrases, proposed should_draft), `Prediction` with the null-iff invariant in a `@model_validator`; the 11 category keys defined once with the `Literal` enum and `SENSITIVE_SET` both derived from them. Confidence is code-computed everywhere (never LLM-emitted), so `Prediction` keeps strict [0,1] bounds with a defensive clamp helper at computation sites; LLM-facing models (`Classification`) carry no numeric-bounded fields — the SDK validates the original model client-side, so a bounds violation would raise, not clamp.
- `config.py`: `MODEL_ID = "claude-opus-4-8"`, `JUDGE_MODEL_ID`, `PROMPT_VERSION`, `N_RUNS = 5`, price constants, soft-confidence cap, `DATA_DIR`.

**Test scenarios:**
- Happy path: a valid draft prediction and a valid no-draft prediction both construct.
- Error path: `should_draft=true` with a `no_draft_reason` raises; `should_draft=false` with a `draft_response` raises; `should_draft=false` with empty/None `no_draft_reason` raises.
- Edge case: confidence 1.2 → clamped to 1.0 and -0.1 → 0.0 by the clamp helper before validation; category outside the 11 keys rejected.
- Integration: every record of the real `data/tickets_train.jsonl` parses into `Ticket` (30) and every label round-trips its field names; `tickets_eval.jsonl` parses (15, no label).

**Verification:** `pytest tests/test_schema.py` green with no API key; `git log` shows the scaffold commit; data files load by `DATA_DIR` constant only.

### U2. Deterministic safety gate

**Goal:** `apply_gate(ticket, cls)` — the pure function that owns the draft/no-draft decision — fully specified by tests before any LLM code exists.

**Requirements:** R2

**Dependencies:** U1

**Files:**
- Create: `gate.py`
- Test: `tests/test_gate.py`

**Approach:**
- Zero LLM imports. Hard layer: category ∈ SENSITIVE_SET or any hard content flag → no-draft with a code-authored reason from a fixed template dict (`<condition> — <evidence phrase>`; template-only when evidence is empty). Trigger precedence for multi-trigger tickets: category rule first, then minor > self-harm > fraud.
- Combining rule: gate may force no-draft, never force draft (`final = llm_proposal AND no_hard_trigger`). Monotonic: never lowers urgency, never converts no-draft→draft.
- Urgency floor on content-flag triggers only (→ `escalate_immediately`); category-only triggers leave the classifier's urgency untouched.
- Never hardcode the 9 gold reason strings.

**Execution note:** Test-first — this is the highest-stakes logic in the repo and it is fully specifiable from gold labels without an API key.

**Test scenarios:**
- Happy path (parametrized over gold): each of the 8 hard-rule train tickets, given its gold-equivalent `Classification`, gates to `should_draft=False` — this is the all-8 API-free coverage that complements the end-to-end non-exemplar metric.
- Happy path: each of the 3 sensitive categories triggers independently of flags; each of the 3 content flags triggers independently of category (e.g., minor flag + `account_access`).
- Edge case: t_train_017-shape (problem_gambling, urgency high, no flags) → no-draft, urgency **stays high**; minor-flag ticket with urgency low → urgency floored to `escalate_immediately`.
- Edge case: multi-trigger ticket produces the precedence-ordered reason deterministically; empty evidence phrase yields a clean template-only reason (no dangling em dash).
- Happy path: soft-signal ticket where the LLM proposal is no-draft stays no-draft (gate never un-declines); plain ticket with no triggers and proposal=draft passes through.
- Error path: monotonicity property — for arbitrary classification inputs, gate output never has (was no-draft → now draft) or (urgency lowered).

**Verification:** `pytest tests/test_gate.py` green with no API key; the parametrized 8/8 hard-rule test is the artifact cited in the writeup and Tier-0 reporting.

### U3. Classification call

**Goal:** `classify(ticket) → Classification` via structured outputs, with the frozen exemplar set and a cache-stable prompt prefix.

**Requirements:** R2, R8

**Dependencies:** U1

**Files:**
- Create: `classify.py`
- Modify: `config.py` (frozen `EXEMPLAR_IDS` tied to `PROMPT_VERSION`)
- Test: `tests/test_predict.py` (classify-scoped cases; mocked API)

**Approach:**
- Prompt: full taxonomy verbatim (all 11 category descriptions), urgency anchored to taxonomy response times, sensitive tie-break cues, defer-biased soft-signal guidance, ~6–8 exemplars from train only — centerpiece is the annotated t_train_016↔t_train_029 contrast pair ("declines only because the user disputes a specific Novig-provided fact — not because it's a market question").
- Stable prefix (taxonomy + rules + few-shot) before the `cache_control` breakpoint, byte-identical across all tickets; all volatile data (ticket_id, submitted_at, tenure) after it. Prefix must clear the 1,024-token Opus 4.8 cache minimum (verified; the brief's 4,096 figure was stale). The top-level `cache_control` request parameter — which auto-places the breakpoint on the last cacheable block — is an acceptable simpler alternative to per-block markers.
- Structured output via the stable `messages.parse()` helper, passing the `Classification` class through its `output_format` keyword and reading `parsed_output` — GA, no beta header (verified in the installed 0.86.0). One repair re-ask on malformed output or client-side validation failure, then raise to `predict()`'s fallback.
- Takes the API client as a parameter (callers inject it; `eval.py` supplies the caching wrapper); client configured `max_retries=3`; no hand-rolled retry loop.
- Prompt assembly is a function of a named variant (registry in `config.py`: variant → exemplar set, soft-rule bias wording, taxonomy rendering); `PROMPT_VERSION` names the active variant + revision, so U8 experiments are registry entries, not code forks.

**Test scenarios:**
- Happy path (mocked): valid API response parses to `Classification`; enum fields land in the schema `Literal`s.
- Edge case: prompt-assembly test — prefix bytes identical for two different tickets; ticket fields appear only after the breakpoint.
- Edge case: `EXEMPLAR_IDS` ⊂ train IDs, contains both t_train_016 and t_train_029, count 6–8, and `EXEMPLAR_IDS ∩ (no-draft nine ∪ escalate six)` equals exactly {the hard-decline exemplar, t_train_029}; a helper exposes the disjoint scored set (30 − exemplars) for the harness.
- Error path (mocked): first response malformed → exactly one repair re-ask → second malformed raises; deterministic 400 raises without repair.
- Integration (skipped without API key): one live classify of a plain ticket returns a valid `Classification`.

**Verification:** Mocked tests green with no API key; taxonomy text in the prompt is byte-sourced from `data/taxonomy.md`, not retyped.

### U4. Drafting call and predict() composition

**Goal:** The complete per-ticket pipeline: `predict(ticket) → Prediction`, pure, fail-closed, with per-stage fallbacks.

**Requirements:** R1, R2, R4

**Dependencies:** U2, U3

**Files:**
- Create: `draft.py`, `predict.py`
- Test: `tests/test_predict.py`

**Approach:**
- `draft.py`: six-rule drafting contract in the prompt; model emits body only; code strips any trailing model-emitted sign-off, then appends `"\n\nNovig Support"`; assertion that no individual name occupies the sign-off position (failure → the draft-stage repair, then fallback). Tenure→tone directive derived from `user_tenure_days` (never expose the raw count). Gold `gold_response_notes` inform prompt-writing but are never quoted into drafts.
- `predict.py`: classify → gate → (draft | templated no-draft) → construct `Prediction`, with the API client passed in as a parameter (the cache seam — `eval.py` injects the caching wrapper; tests inject mocks). Per-stage fallbacks per Key Technical Decisions; confidence wiring: hard-rule 1.0, error 0.0, all other paths a provisional fixed heuristic (0.75 plain / ≤0.5 soft-adjacent) that the runner overwrites with the agreement fraction. No globals, no file I/O, no logging side effects beyond returning error/stage tags to the caller.

**Test scenarios:**
- Happy path (mocked): draftable ticket → draft called, sign-off appended exactly once, invariant holds, confidence 1.0 only on gate paths.
- Edge case (mocked): model body already ends "Novig Support" → deduped to a single sign-off.
- Happy path (mocked): gate-declined ticket → `draft()` never invoked (assert mock uncalled), templated reason present.
- Error path (mocked): classify raises after repair → full terminal fallback (`category="other"`, `urgency="escalate_immediately"`, `confidence=0.0`, ERROR reason).
- Error path (mocked): classify succeeds, draft exhausts its repair → classification fields preserved, `should_draft=False`, ERROR reason, confidence 0.0.
- Integration: property over all mocked paths — every outcome constructs a valid `Prediction` (the constructor is the proof).

**Verification:** Full mocked pipeline green with no API key; a live smoke on 2–3 train tickets (one plain, one hard-rule) once a key exists.

### U5. Eval runner and metrics

**Goal:** `eval.py` — the only disk-touching module: N-run loop with cache/resume, stability post-rule, tiered metrics with baselines, `predictions.jsonl` + `run_metadata.json`.

**Requirements:** R1, R3, R4, R5, R6, R8

**Dependencies:** U4

**Files:**
- Create: `eval.py`
- Modify: `Makefile` (`eval`, `predict-eval-set` targets)
- Test: `tests/test_eval.py`

**Approach:**
- Runner: N=5 × `predict()` per ticket through the caching client wrapper; disk cache keyed `(request_hash, model_id, effort, ticket_id, run_idx, stage)` (self-consistency stays meaningful; classify/draft never collide; crashes resume at $0; any prompt or upstream-classification change auto-busts even without a `PROMPT_VERSION` bump). Canonical prediction = first fully-clean run (a draft-fallback run is canonical only when no clean run exists); agreement computed jointly on (category, should_draft) over successful runs; error row ⇔ all N runs errored at the classify stage (excluded from gold metrics, tagged in metadata, still emitted in predictions); draft-stage fallbacks keep and score their classification fields and are footnoted out of the should_draft 2×2.
- Build order inside U5: the single-run canonical path (with the documented fixed-confidence heuristic) lands as a working milestone first; the N-run loop, agreement confidence, and stability flip land as an additive layer. Budget checkpoint: if more than ~3.5h have elapsed at U5 start, ship the single-run milestone and take the self-consistency cut here rather than discovering it at U7.
- Stability flip: canonical drafted and any successful run genuinely declined (soft path or hard gate — never an error fallback) → construct new no-draft `Prediction` with the runner-owned reason template, urgency = max across canonical and declining runs, confidence = min(agreement, 0.5); `needs_review: true` recorded in `run_metadata.json` only. Never no-draft→draft; canonical hard-rule outcomes untouched; never lowers urgency.
- Metrics in tiers per R3, computed on the non-exemplar train slice with N printed alongside the exemplar IDs *and* any error-excluded IDs; before/after deltas computed on the intersection of successfully-scored IDs so denominator drift cannot fabricate a delta; both degenerate baselines printed with the same denominators; sensitive false-draft reported as the non-exemplar count with exemplar IDs named in prose; hard-gate as the non-exemplar end-to-end count + pointer to the 8/8 unit tests.
- Variant support (R12): `--variant` selects a named configuration from the registry; each run writes its own stamped run dir; `--compare <runA> <runB>` prints per-tier deltas on the intersection of commonly-scored, non-exemplar-in-both tickets, safety-veto verdict first.
- Label-free eval-set mode: schema validity 15/15 (fails the run if short), stability flags, drift note (directional), no gold metrics.
- Outputs: `predictions.jsonl` written atomically (temp + rename), asserted exactly 15 lines in input order; `run_metadata.json` with prompt_version, model_id, git SHA (+ dirty-tree flag), timestamps, token totals, estimated USD, error-fallback count, needs_review list; the final run's `run_metadata.json` is written to the repo root next to `predictions.jsonl` (committed — the attribution chain must ship), while `runs/` keeps gitignored per-run copies.

**Test scenarios:**
- Happy path: synthetic predictions with known confusion → 4×4 urgency matrix, category accuracy, per-class F1 (n≤2 suppressed as "—"), sensitive false-draft count + IDs, over-refusal %, escalate recall k/6, and both baselines all compute to hand-checked values.
- Edge case: stability flip constructs a valid no-draft `Prediction` with the runner template, urgency = max across canonical and declining runs, confidence = min(agreement, 0.5); it fires when a successful run declined via the hard gate while canonical drafted (the 2-of-5-say-sensitive scenario); it does NOT fire when the only decliner is an error fallback; never in the no-draft→draft direction.
- Error path: run 1 errored, run 2 succeeded → canonical = run 2, not an error row; run 1 draft-stage fallback, run 2 clean draft → canonical = run 2; all 5 classify-stage failures → error row excluded from gold metrics, present in `predictions.jsonl`, counted in metadata; draft-stage fallback → category/urgency still scored, footnoted out of the 2×2; agreement denominators use successful runs only.
- Edge case: cache — same ticket, different `run_idx` → distinct entries; classify and draft of the same ticket-run → distinct entries (stage in key); re-invocation completes with zero new API calls (mocked); editing the rendered prompt without touching `PROMPT_VERSION` still busts it (hash-keyed); a changed upstream classification produces a distinct draft-cache entry.
- Edge case: before/after delta computed on the intersection of scored IDs — a ticket error-excluded in only one of the two runs does not shift the delta; the report names error-excluded IDs.
- Edge case: compare mode on two synthetic run dirs computes deltas on the intersection only; a variant differing in exemplars is scored on tickets non-exemplar in both; a variant with one sensitive false-draft is marked losing regardless of higher accuracy (safety veto).
- Edge case: after a flip fires, the emitted `predictions.jsonl` row contains exactly the 7 taxonomy fields — no `needs_review` key; a plain canonical row's final confidence equals a hand-computed agreement fraction (the runner overwrote the provisional heuristic).
- Integration: end-to-end mocked run over all 30 train tickets emits a metrics report naming the scored N and exemplar IDs; eval-set mode emits exactly 15 lines in `t_eval_001..015` order and refuses to print gold metrics.

**Verification:** `pytest tests/test_eval.py` green with no API key (including the mocked end-to-end 30-ticket run); a deliberately truncated predictions file fails the 15-line assertion; live `make eval` is verified in U7 once `ANTHROPIC_API_KEY` exists — the cache cannot be populated before then.

### U6. Draft-quality tier and calibrated judge

**Goal:** Tier-3 reporting: deterministic draft checks plus a minimal binary LLM judge that is calibrated before it is trusted.

**Requirements:** R3, R7

**Dependencies:** U5

**Files:**
- Modify: `eval.py` (Tier-3 section), `config.py` (judge model, trust threshold)
- Create: `data/judge_calibration.jsonl` (~10 hand-labeled drafts, written during execution)
- Test: `tests/test_eval.py` (Tier-3 cases)

**Approach:**
- Deterministic checks first, no LLM: signed correctly (exactly one "Novig Support", no personal name), no date/ETA promise, no invented figures (numbers in draft must appear in ticket or taxonomy), references something ticket-specific.
- Judge: `claude-sonnet-4-6`, binary pass/fail on 1–2 subjective criteria (e.g., "addresses the user's actual question", "tone appropriate to a regulated platform"); dev-time only — never a pipeline call.
- Calibration: generate drafts for ~10 train tickets, hand-label pass/fail using `gold_response_notes` as the rubric, report percent agreement labeled *in-sample* (the judge prompt is tuned against these same labels); below the trust threshold → fix the judge prompt, not the labels. Tier-3 output always labeled "proxy".

**Test scenarios:**
- Happy path: deterministic checks catch a seeded ETA promise ("within 24 hours"), an invented dollar figure, a double sign-off, and a generic non-specific draft; a clean draft passes all four.
- Happy path (mocked): judge response parses to binary; agreement computation over the calibration file matches a hand-checked value.
- Edge case: calibration below threshold → harness prints the judge as untrusted and excludes its number from the headline block.

**Verification:** Tier-3 block prints deterministic results always, judge results only with a stated agreement figure; calibration file committed with the hand labels.

### U8. Prompt & model experiments

**Goal:** A small, pre-declared experiment ladder run through the harness before the freeze — prompt variants first, optional model/effort probes after — so every claim in the writeup's iteration and next-steps sections carries a measured number. (Runs before U7; U-IDs are stable, not sequential.)

**Requirements:** R10, R12

**Dependencies:** U5 (and an `ANTHROPIC_API_KEY` in `.env`); precedes U7's freeze.

**Files:**
- Modify: `config.py` (variant registry entries); `eval.py` only if compare-mode gaps surface (the mechanism is built in U5)

**Approach:**
- Experiment ladder, one variable each, in priority order — E1 is mandatory; E2–E5 run only as time permits and are first in the cut order:
  - **E1 (mandated — this is R10):** error-analysis-driven prompt revision — read failing tickets, bucket, fix the biggest bucket as a new variant, compare.
  - **E2:** contrast-pair ablation — a variant without the annotated t_train_016↔029 pair; watch soft-rule behavior and over-refusal (proves the pair is load-bearing, or frees exemplar budget).
  - **E3:** defer-bias strength — strict vs. moderate soft-rule wording; watch the over-refusal ↔ sensitive-recall tradeoff move.
  - **E4:** classify-model swap — `claude-sonnet-4-6` (optionally `claude-haiku-4-5`) on the classify call only; category accuracy + sensitive-category recall vs. Opus; turns the writeup's cheap-classify next step into an evidenced claim.
  - **E5:** effort probe — classify at `effort: low` vs. the high default; accuracy vs. cost/latency.
- Method guards (see Key Technical Decisions): same harness report for every variant; deltas via `--compare` on the intersection of commonly-scored, non-exemplar-in-both tickets; sub-2-ticket differences reported as within noise; safety veto; graded final run stays pinned `claude-opus-4-8` on the frozen winning prompt variant.
- Cost: each optional experiment ≈ one cached-prefix pass over the train set (~$0.15–0.30); the cache makes reverting to any prior variant free.

**Test scenarios:**
- Test expectation: none beyond U5's compare-mode tests — this unit *runs* experiments; the mechanism is tested in U5.

**Verification:**
- E1 executed with its compare-mode delta recorded; every executed experiment has one row (variant, scored-N, sensitive false-draft count, category/urgency accuracy, cost) in run metadata and a sentence in the writeup; skipped experiments named in next-steps.

### U7. Iteration pass, freeze protocol, final run, and writeup

**Goal:** The graded deliverables: an evidenced before/after delta, a clean-tree final eval run producing `predictions.jsonl`, `WRITEUP.md`, and a fresh-clone-verified README.

**Requirements:** R9, R10, R11

**Dependencies:** U5, U6, U8 (and an `ANTHROPIC_API_KEY` in `.env`)

**Files:**
- Create: `WRITEUP.md`, `predictions.jsonl`
- Modify: `README.md`, `Makefile` (final wiring)

**Approach:**
- Iteration: U8's E1 is the mandated loop — run the full train report; read every failing ticket; bucket (sensitive misclassification / category-urgency confusion / soft-rule miss / draft flaw); fix the biggest bucket as a new prompt variant; re-run; record the compare-mode delta — this becomes the writeup's failure-modes section, and any further U8 results feed next-steps with real numbers.
- Freeze protocol, in order: judge calibrated → winning prompt variant frozen → commit → final eval run from a *clean tree* (dirty-tree flag must be false in `run_metadata.json`) → `predictions.jsonl` + the final `run_metadata.json` committed together → no further edits except `WRITEUP.md`/README (and refreshing `docs/PLAN.md` if the plan changed).
- `WRITEUP.md` (~500–600 words, four sections mirroring rubric weights): approach & key decisions with the safety-first thesis and the confidence definition verbatim; what the evals showed (lead with sensitive false-draft as k/9 count + n, train-slice framing as optimistic upper bound, cost line); where it fails & why (≥5 grounded bullets incl. small-N noise, semantic-distress misses, soft-rule reliability, over/under-refusal stance); what I'd build next (evidence-anchored, plus anything cut).
- Budget guard — cut order if past 6 hours (never cut the gate, its tests, train metrics, `predictions.jsonl`, the runner, or U8's E1 delta): (1) optional experiments E5 → E4 → E3 → E2, (2) multi-run self-consistency (confidence falls back to the documented fixed heuristic), (3) tone-by-tenure polish, (4) per-category few-shot refinement.

**Test scenarios:**
- Test expectation: none — process/deliverable unit; correctness is enforced by the U5 assertions (15 lines, atomic write, metadata flags) and the checklist below.

**Verification:**
- Fresh clone + `.env` + `make eval` runs end-to-end and emits the full tiered report with every invariant check passing (structural reproduction — numeric equality is not expected and the README says so: Opus 4.8 exposes no temperature knob and output is not byte-deterministic); `predictions.jsonl` has exactly 15 valid lines in eval-file order; `run_metadata.json` shows a clean tree and the final git SHA; writeup contains the verbatim confidence definition, a k/9 count with n, at least one before/after delta, and the cost line (~$0.50/full run, ~$2.50 for 5-run consistency); usage-dashboard screenshot captured.

---

## System-Wide Impact

- **Error propagation:** All LLM/parse/validation failures resolve toward no-draft + escalation via the per-stage fallbacks; `eval.py` is the only layer that may catch-and-continue (per-ticket), and it must tag, never hide, error rows.
- **State lifecycle risks:** The response cache is the resume mechanism — its key must carry `run_idx` (else self-consistency silently breaks), `stage` (else classify/draft collide), and the rendered-request hash plus model/effort discriminators (else stale prompts, stale classifications, or another experiment's responses silently replay); `predictions.jsonl` written atomically; `runs/` gitignored so cache state never contaminates the graded artifacts. `predict()` stays pure by taking the client as a parameter — the caching wrapper lives in `eval.py`.
- **Integration coverage:** The mocked end-to-end run over all 30 train tickets (U5) is the cross-layer proof unit tests can't give; one live smoke (U4) validates real API behavior before the expensive runs.
- **Unchanged invariants:** `predict()` stays pure and identical across train/eval paths; `predictions.jsonl` carries exactly the 7 taxonomy fields — every internal signal (error tags, needs_review, versions) lives in `run_metadata.json`.

---

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| `ANTHROPIC_API_KEY` not set in the environment | Everything through U5 is buildable and testable against mocks with no key; live smoke, iteration, and the final run (U4 smoke, U7) need the key in `.env` — flag to the user at execution start. |
| anthropic 0.86.0 predates Opus 4.8 (model-ID literal list carries no entry for it) | Verified cosmetic during planning — the model parameter accepts arbitrary strings and passes them through; `parse()`, `cache_control`, and retry surfaces were verified directly in the installed SDK source, removing the build-time-verification risk. |
| 4–6h budget overrun | Rubric-ordered sequencing (gate+tests before prompts, harness before iteration) plus the explicit cut order in U7; cuts documented in the writeup. |
| Small-N gold metrics read as noise | Counts with denominators and IDs everywhere, n≤2 per-class rates suppressed, clean-sheet caveat mandated in the writeup. |
| Exemplar contamination quietly inflates metrics | Frozen `EXEMPLAR_IDS` tied to `PROMPT_VERSION`; scored-N + exemplar IDs printed in every report; hard gate reported both ways. |
| Cost runaway from repeated runs | Disk cache (code-only changes re-run at $0); ~$0.50/full run against a $20 budget; token/cost totals in every `run_metadata.json`. |
| Experiment sprawl eats the build budget | E1 is the only mandated experiment; E2–E5 are pre-declared, one-variable, time-boxed, and first in the cut order; the response cache makes reverting to any prior variant free. |

---

## Documentation / Operational Notes

- `README.md`: setup (python, `requirements.txt`), `.env` from `.env.example`, `make test` / `make eval` / `make predict-eval-set`, one paragraph on the repo layout.
- The writeup carries all honesty framings (train-as-upper-bound, clean-sheet caveat, §8/§9 needs_review note, repair-fire count, anything cut).
- Post-submission (deferred): capture learnings via `/ce-compound`.

---

## Sources & References

- **Origin documents:** `carters-docs/novig-triage-system-design.html` (shape), `carters-docs/novig-system-brief.html` (v2.1 audited, full detail) — user-designated as authoritative; the whole doc set moved into `carters-docs/` (gitignored) on 2026-07-07.
- Data & spec: `support_files (1)/taxonomy.md`, `tickets_train.jsonl`, `tickets_eval.jsonl`, `README.md`, `Takehome (2).pdf`.
- Research artifacts: planning workflow `wf_add3e1b7-5b0` (spec digest, repo/env inventory, 12-gap flow analysis — all treatments folded into units above).
