"""draft(ticket, cls, client, variant) -> str — LLM call 2, plain-prose body only.

The model writes the body; code owns the sign-off: any trailing model-emitted
sign-off is stripped deterministically, then "\\n\\nNovig Support" is appended, and
a personal-name signature in the sign-off position is treated as malformed output
(one repair re-ask, then failure to predict()'s draft-stage fallback).

Gold `gold_response_notes` are labels — they inform how this prompt was written,
but are never fed to the model at inference time.
"""
import re

import config
from schema import SIGN_OFF, Classification, Ticket


class DraftError(RuntimeError):
    """Drafting failed after the single permitted repair re-ask."""


_DRAFT_CONTRACT = """\
You draft support replies for Novig, a regulated peer-to-peer sports prediction
exchange. A human support agent reviews every draft before it is sent. Write the
reply BODY ONLY, following all six rules:

1. Acknowledge what the user actually said — reference their specific situation
   (amounts, dates, features they named), never a generic opener.
2. Never promise outcomes or dates you cannot verify: no delivery dates, no
   resolution ETAs, no "this will be fixed by X".
3. Tell the user concretely what happens next (e.g., ops will check the status and
   follow up; a human will confirm).
4. Never invent policy, numbers, or facts. If something needs verification, say a
   human will confirm it.
5. Do not include any sign-off, closing, or name — no "Best regards", no agent
   names. The system appends the official sign-off. Never sign as an individual.
6. Match tone to the user's tenure per the directive given, without ever mentioning
   how long they have been a user or that their tenure is known.
"""

_NAME_SIGNATURE_RE = re.compile(
    r"(?im)^(best|thanks|thank you|regards|sincerely|cheers)[,.!]?\s*\n+\s*[A-Z][a-z]+\s*$"
)


def tone_directive(tenure_days: int) -> str:
    if tenure_days < 30:
        return "Brand-new user: welcoming, explain basics plainly, avoid exchange jargon."
    if tenure_days <= 365:
        return "Established user: direct and efficient; skip beginner explanations."
    return "Long-tenured user: familiar, appreciative tone; be concise and specific."


def build_draft_prefix() -> str:
    """Stable, cacheable drafting contract — byte-identical across tickets."""
    return _DRAFT_CONTRACT


def build_draft_user_message(ticket: Ticket, cls: Classification) -> str:
    return (
        f"Tone directive: {tone_directive(ticket.metadata.user_tenure_days)}\n"
        f"Ticket category: {cls.category} | urgency: {cls.urgency}\n\n"
        f"subject: {ticket.subject}\n"
        f"body: {ticket.body}\n\n"
        f"Write the reply body now (no sign-off)."
    )


def _strip_model_sign_off(body: str) -> str:
    text = body.strip()
    # Deterministically remove a trailing model-emitted official sign-off (with any
    # immediately preceding dash/comma line), then re-strip.
    while text.endswith(SIGN_OFF):
        text = text[: -len(SIGN_OFF)].rstrip(" \n\t-—–,")
    return text


def _malformed(body: str) -> str | None:
    if not body.strip():
        return "empty draft body"
    if _NAME_SIGNATURE_RE.search(body.strip()):
        return "personal-name signature in the sign-off position"
    return None


def draft(ticket: Ticket, cls: Classification, client, variant_name: str = None) -> str:
    variant = config.PROMPT_VARIANTS[variant_name or config.ACTIVE_VARIANT]
    system = [
        {
            "type": "text",
            "text": build_draft_prefix(),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    messages = [{"role": "user", "content": build_draft_user_message(ticket, cls)}]

    last_problem = None
    for attempt in range(1 + config.MAX_REPAIR_ASKS):
        response = client.messages.create(
            model=config.MODEL_ID,  # drafting always uses the pinned drafter model
            max_tokens=1500,
            system=system,
            messages=messages,
        )
        body = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        body = _strip_model_sign_off(body)
        problem = _malformed(body)
        if problem is None:
            return f"{body}\n\n{SIGN_OFF}"
        last_problem = problem
        messages = messages + [
            {
                "role": "user",
                "content": (
                    f"Your previous draft was rejected: {problem}. Rewrite the reply "
                    "body only — no sign-off, no closing, no names."
                ),
            }
        ]
    raise DraftError(
        f"drafting failed after {config.MAX_REPAIR_ASKS} repair re-ask(s) for "
        f"{ticket.ticket_id}: {last_problem}"
    )
