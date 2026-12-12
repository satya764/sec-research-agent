"""Human review: answers the agent can't back up wait for a person before anyone sees them."""

from __future__ import annotations

from .models import AskResult

HELD_ANSWER = "This answer is waiting for a reviewer. Check back with its review id."
REJECTED_ANSWER = "A reviewer rejected this answer."


def review_reasons(result: AskResult) -> list[str]:
    """Why a person should check this answer first. An empty list means it can go out."""
    if result.blocked or not result.found:
        return []  # a refusal or "Not found in filings." is already the safe answer
    reasons = []
    if result.invalid_citations:
        reasons.append("cites sources it never retrieved: " + ", ".join(result.invalid_citations))
    if not result.citations:
        reasons.append("answer has no sources")
    return reasons


def held(result: AskResult, review_id: str) -> AskResult:
    """What the asker sees while the answer waits: the reasons, not the answer."""
    return result.model_copy(update={
        "status": "pending_review", "review_id": review_id, "review_reasons": review_reasons(result),
        "answer": HELD_ANSWER, "value": None, "unit": None, "citations": [],
    })


def rejected(result: AskResult, review_id: str) -> AskResult:
    return result.model_copy(update={
        "status": "rejected", "review_id": review_id,
        "answer": REJECTED_ANSWER, "value": None, "unit": None, "citations": [],
    })
