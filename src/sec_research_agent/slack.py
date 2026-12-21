"""Slack buttons on held answers: verify that a click really came from Slack, then read the decision.

Slack signs every request with the app's signing secret (HMAC-SHA256 over "v0:{timestamp}:{body}").
Requests older than 5 minutes are refused so a captured request can't be replayed later.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import NamedTuple
from urllib.parse import parse_qs

MAX_AGE = 300
# action_id -> (what is being decided, approve?)
ACTIONS = {
    "review_approve": ("review", True), "review_reject": ("review", False),  # held answers
    "mcp_approve": ("mcp", True), "mcp_reject": ("mcp", False),  # MCP tool calls waiting for approval
}


class Click(NamedTuple):
    kind: str
    item_id: str
    approve: bool
    user: str  # display name, for messages only: anyone can change theirs
    user_id: str  # Slack's stable user id: what permission checks use
    response_url: str


def verify(secret: str, timestamp: str, body: bytes, signature: str, now: float | None = None) -> bool:
    if not (secret and timestamp and signature):
        return False
    try:
        if abs((now or time.time()) - int(timestamp)) > MAX_AGE:
            return False
    except ValueError:
        return False
    base = b"v0:" + timestamp.encode() + b":" + body
    expected = "v0=" + hmac.new(secret.encode(), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def parse_action(body: bytes) -> Click | None:
    """Which button was clicked, on what, by whom, from a block_actions payload. None if it isn't ours."""
    raw = parse_qs(body.decode()).get("payload", [""])[0]
    try:
        payload = json.loads(raw)
        action = payload["actions"][0]
        item_id = action["value"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if payload.get("type") != "block_actions" or action.get("action_id") not in ACTIONS:
        return None
    user = payload.get("user", {})
    who = user.get("username") or user.get("name") or user.get("id") or "someone"
    kind, approve = ACTIONS[action["action_id"]]
    return Click(kind, item_id, approve, who, user.get("id", ""), payload.get("response_url", ""))
