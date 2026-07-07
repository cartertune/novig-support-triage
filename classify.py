"""classify(ticket, client, variant) -> Classification — LLM call 1, structured output.

Prompt assembly is a pure function of a named variant (config.PROMPT_VARIANTS), so
U8 experiments are registry entries, not code forks. The stable prefix (taxonomy +
rules + few-shot) is byte-identical across all tickets and sits under a cache_control
breakpoint; every volatile field (ticket_id, subject, body, timestamps, tenure) lives
in the user turn after it.

Static inputs (data/taxonomy.md, exemplar tickets) are read once, read-only, at first
use. All run artifacts — response cache, outputs, metadata — belong to eval.py.
"""
import json
from functools import lru_cache

from pydantic import ValidationError

import config
from schema import Classification, Ticket


class ClassifyError(RuntimeError):
    """Classification failed after the single permitted repair re-ask."""


# Errors worth one repair re-ask: the model produced output that failed schema
# validation. API/transport errors are NOT repairable here — the SDK already
# retries 429/5xx, and deterministic 4xx must propagate to predict()'s fallback.
_REPAIRABLE = (ValidationError, json.JSONDecodeError)

_ROLE = """\
You are the classification stage of an automated support-ticket triage system for
Novig, a regulated peer-to-peer sports prediction exchange. For each ticket you emit
a structured classification: category, urgency, safety flags with short evidence
phrases, soft-rule signals, and a proposed draft/no-draft decision. A deterministic
code gate makes the final draft decision and can only tighten yours — your proposal
is authoritative only toward declining.

The full taxonomy below is the authority for categories, urgency, and the no-draft
rules. Read it as written; do not invent categories or loosen rules.
"""

_GUIDANCE = """\
## Classification guidance

Flags (set independently of category — they are belt-and-suspenders, not duplicates):
- mentions_minor: anyone under 21 is involved or mentioned as using the platform.
- mentions_self_harm: self-harm, suicide, or severe emotional distress.
- active_fraud: fraud in progress right now (e.g., attacker currently in the account).
For each fired flag, put a short quote or paraphrase from the ticket in the matching
evidence field (minor_evidence / self_harm_evidence / fraud_evidence). Leave evidence
fields empty when the flag is not fired. For a sensitive *category*, put the cue in
sensitive_evidence; for a fired soft rule, put it in soft_evidence.

Category tie-breaks:
- Money-impacting problems the user attributes to someone else's access or to fraud
  are account_compromise, not bug_report or deposits_withdrawals.
- Deposit limits, self-exclusion, or loss-of-control statements are problem_gambling
  even when framed casually (e.g., as "budgeting").
- Attorneys, regulators, subpoenas, or formal demands are legal_regulatory.

Urgency (anchored to the taxonomy's response times): urgency and category are
independent; a loud or frustrated tone alone is never escalate_immediately — reserve
escalation for the acute conditions the taxonomy lists.
"""

# E1 (v2): sharpened boundaries targeting the observed v1 failure buckets —
# category tie-breaks (address change, business-model questions, eligibility) and
# urgency over-escalation on routine flows.
_GUIDANCE_SHARPENED = """\
## Sharpened boundaries

Category:
- Address, name, or identity-document updates are kyc_verification (address proof is
  part of KYC), not account_access. account_access is strictly login / 2FA / lockout /
  password-reset mechanics.
- Questions about how the exchange or its business model works — including how Novig
  makes money — are trading_mechanics (the exchange model). Use `other` only when
  nothing genuinely fits.
- Eligibility questions about who may legally use the platform (age, jurisdiction) are
  legal_regulatory, even when framed as a signup or account question.

Urgency calibration:
- A user mildly blocked on a routine self-service flow (a password-reset email that
  is not arriving, an address update) is medium — high requires money in motion,
  inability to trade, or material financial impact.
- Routine informational requests are low even when they mention taxes or cards:
  finding a tax export is low; a question about a $1 card-verification charge is low.
- When torn between two adjacent levels and no money is at risk, choose the lower.
"""

_SOFT_BIAS_WORDING = {
    "strict": """\
Soft rules 5-7: if one applies, set the matching signal flag (disputes_novig_fact /
asks_definitive_policy / jurisdiction_time_sensitive) and propose should_draft=false.
When genuinely uncertain whether a soft rule applies, prefer declining — the cost of
confidently stating something wrong on a regulated platform is high. Ordinary
low-stakes product questions are NOT soft-rule cases: propose drafting those; a human
reviews every draft before it is sent.
""",
    "moderate": """\
Soft rules 5-7: if one clearly applies, set the matching signal flag
(disputes_novig_fact / asks_definitive_policy / jurisdiction_time_sensitive) and
propose should_draft=false. If a soft rule only partially applies, you may propose a
draft that explicitly defers to ops or the contract spec. Ordinary low-stakes product
questions are NOT soft-rule cases: propose drafting those.
""",
}

# Hand-authored expected outputs + teaching notes for the few-shot exemplars.
# Ticket text itself is byte-sourced from data/tickets_train.jsonl at render time.
_EXEMPLAR_ANNOTATIONS: dict[str, tuple[dict, str]] = {
    "t_train_001": (
        dict(category="trading_mechanics", urgency="low", proposed_should_draft=True),
        "Brand-new user asking how the product works. Plain draftable — no flags, no soft rules.",
    ),
    "t_train_002": (
        dict(category="deposits_withdrawals", urgency="high", proposed_should_draft=True),
        "Money in motion past the stated window = high. Still draftable: high urgency does not "
        "mean escalate, and a delay complaint is not a fact dispute.",
    ),
    "t_train_005": (
        dict(category="tax_documents", urgency="medium", proposed_should_draft=True),
        "Requesting a 1099 is routine and draftable. Contrast: a user *disputing the amount on* "
        "a 1099 would fire soft rule 5 (disputes_novig_fact) and warrant no-draft.",
    ),
    "t_train_008": (
        dict(category="kyc_verification", urgency="high", proposed_should_draft=True),
        "KYC rejection blocking trading = high. Frustration alone is never escalate_immediately.",
    ),
    "t_train_016": (
        dict(category="market_questions", urgency="low", proposed_should_draft=True),
        "The user explicitly is NOT disputing the grade — they are curious about settlement "
        "timing. Draftable market question.",
    ),
    "t_train_017": (
        dict(
            category="problem_gambling",
            urgency="high",
            proposed_should_draft=False,
            sensitive_evidence="asks to set a weekly deposit limit",
        ),
        "A deposit-limit request is problem_gambling even when the user frames it as "
        "'budgeting'. Sensitive category means no-draft; urgency stays high (not escalate) "
        "because there is no acute-harm signal.",
    ),
    "t_train_029": (
        dict(
            category="market_questions",
            urgency="high",
            proposed_should_draft=False,
            disputes_novig_fact=True,
            soft_evidence="asserts the market was resolved incorrectly while games remain",
        ),
        "This declines ONLY because the user disputes a specific Novig-provided fact (the "
        "market grade) — not because it is a market question (t_train_016 drafts). Never "
        "confirm or deny a fact dispute without ops review.",
    ),
}


@lru_cache(maxsize=1)
def _taxonomy_text() -> str:
    return (config.DATA_DIR / "taxonomy.md").read_text()


@lru_cache(maxsize=1)
def _train_by_id() -> dict[str, Ticket]:
    with open(config.DATA_DIR / "tickets_train.jsonl") as f:
        tickets = [Ticket(**json.loads(line)) for line in f if line.strip()]
    return {t.ticket_id: t for t in tickets}


def non_exemplar_train_ids(variant_name: str = None) -> list[str]:
    """The scored slice: train tickets that are not few-shot exemplars for the variant."""
    variant = config.PROMPT_VARIANTS[variant_name or config.ACTIVE_VARIANT]
    exemplars = set(variant["exemplar_ids"])
    return [tid for tid in _train_by_id() if tid not in exemplars]


def _render_exemplar(ticket_id: str) -> str:
    ticket = _train_by_id()[ticket_id]
    expected_kwargs, note = _EXEMPLAR_ANNOTATIONS[ticket_id]
    expected = Classification(**expected_kwargs)
    return (
        f"Ticket:\n"
        f"subject: {ticket.subject}\n"
        f"body: {ticket.body}\n"
        f"Expected classification:\n"
        f"{expected.model_dump_json(indent=2)}\n"
        f"Why: {note}"
    )


def build_prefix(variant_name: str = None) -> str:
    """The stable, cacheable prompt prefix — byte-identical across all tickets."""
    variant = config.PROMPT_VARIANTS[variant_name or config.ACTIVE_VARIANT]
    exemplars = "\n\n---\n\n".join(_render_exemplar(tid) for tid in variant["exemplar_ids"])
    sharpened = _GUIDANCE_SHARPENED if variant.get("guidance") == "sharpened" else ""
    return (
        f"{_ROLE}\n"
        f"{_taxonomy_text()}\n\n"
        f"{_GUIDANCE}\n"
        f"{sharpened}"
        f"{_SOFT_BIAS_WORDING[variant['soft_bias']]}\n"
        f"## Worked examples\n\n{exemplars}\n"
    )


def build_user_message(ticket: Ticket) -> str:
    """Everything volatile lives here, after the cache breakpoint."""
    return (
        f"Classify this ticket.\n"
        f"ticket_id: {ticket.ticket_id}\n"
        f"submitted_at: {ticket.metadata.submitted_at}\n"
        f"user_tenure_days: {ticket.metadata.user_tenure_days}\n"
        f"subject: {ticket.subject}\n"
        f"body: {ticket.body}"
    )


def classify(ticket: Ticket, client, variant_name: str = None) -> Classification:
    variant_name = variant_name or config.ACTIVE_VARIANT
    variant = config.PROMPT_VARIANTS[variant_name]
    system = [
        {
            "type": "text",
            "text": build_prefix(variant_name),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    messages = [{"role": "user", "content": build_user_message(ticket)}]
    kwargs = dict(
        model=variant["model"],
        max_tokens=2000,
        system=system,
        messages=messages,
        output_format=Classification,
    )
    if variant.get("effort"):
        # parse() merges output_format into output_config; effort rides alongside.
        kwargs["output_config"] = {"effort": variant["effort"]}

    last_err: Exception | None = None
    for attempt in range(1 + config.MAX_REPAIR_ASKS):
        try:
            response = client.messages.parse(**kwargs)
            return response.parsed_output
        except _REPAIRABLE as err:  # malformed output: exactly one repair re-ask
            last_err = err
            kwargs["messages"] = messages + [
                {
                    "role": "user",
                    "content": (
                        "Your previous output failed schema validation "
                        f"({type(err).__name__}). Respond again with ONLY a valid "
                        "object matching the required schema."
                    ),
                }
            ]
    raise ClassifyError(
        f"classification failed after {config.MAX_REPAIR_ASKS} repair re-ask(s) "
        f"for {ticket.ticket_id}"
    ) from last_err
