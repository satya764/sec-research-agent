"""Tell reviewers in Slack when an answer is waiting for them (Slack incoming webhook)."""

from __future__ import annotations

import logging
from collections.abc import Callable

import httpx

from .models import AskResult

log = logging.getLogger("sec_research_agent.notify")


def review_message(review_id: str, result: AskResult, reasons: list[str]) -> str:
    return "\n".join([
        f"*Answer waiting for review* `{review_id}`",
        f"*Question:* {result.question}",
        f"*Why it was held:* {'; '.join(reasons)}",
        f"*Draft answer:* {result.answer}",
        f"Approve or reject: `POST /reviews/{review_id}` with `{{\"approve\": true}}` or `{{\"approve\": false}}`",
    ])


def notify_review(
    webhook_url: str, review_id: str, result: AskResult, reasons: list[str], post: Callable = httpx.post
) -> bool:
    """Post to Slack. Never raises: a Slack outage must not break /ask. Returns whether it was sent."""
    if not webhook_url:
        return False
    try:
        post(webhook_url, json={"text": review_message(review_id, result, reasons)}, timeout=5.0).raise_for_status()
        return True
    except httpx.HTTPError as err:
        log.warning("Slack review notice for %s failed: %s", review_id, err)
        return False
