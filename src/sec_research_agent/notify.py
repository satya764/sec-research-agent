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


def review_blocks(review_id: str, result: AskResult, reasons: list[str]) -> list[dict]:
    """The same message with Approve / Reject buttons. Clicks go to POST /slack/actions."""
    text = "\n".join([
        f"*Answer waiting for review* `{review_id}`",
        f"*Question:* {result.question}",
        f"*Why it was held:* {'; '.join(reasons)}",
        f"*Draft answer:* {result.answer}",
    ])
    button = lambda label, action, style: {  # noqa: E731
        "type": "button", "text": {"type": "plain_text", "text": label}, "style": style,
        "action_id": action, "value": review_id,
    }
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": text[:3000]}},
        {"type": "actions", "elements": [button("Approve", "review_approve", "primary"),
                                         button("Reject", "review_reject", "danger")]},
    ]


def notify_review(
    webhook_url: str, review_id: str, result: AskResult, reasons: list[str], post: Callable = httpx.post
) -> bool:
    """Post to Slack. Never raises: a Slack outage must not break /ask. Returns whether it was sent."""
    if not webhook_url:
        return False
    try:
        body = {"text": review_message(review_id, result, reasons),  # shown in notifications and old clients
                "blocks": review_blocks(review_id, result, reasons)}
        post(webhook_url, json=body, timeout=5.0).raise_for_status()
        return True
    except httpx.HTTPError as err:
        log.warning("Slack review notice for %s failed: %s", review_id, err)
        return False
