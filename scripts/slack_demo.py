"""Put one demo answer in the review queue and post it to Slack, to try the Approve / Reject buttons.

    STATE_BACKEND=postgres uv run python scripts/slack_demo.py

Run the API with STATE_BACKEND=postgres too, so both share the queue. The answer is marked DEMO and
cites nothing, which is exactly what gets an answer held in real use.
"""

from __future__ import annotations

import uuid

from sec_research_agent.config import get_settings
from sec_research_agent.models import AskResult
from sec_research_agent.notify import notify_review
from sec_research_agent.review import review_reasons
from sec_research_agent.state import build_state


def main() -> None:
    s = get_settings()
    if s.state_backend != "postgres":
        raise SystemExit("Set STATE_BACKEND=postgres here and for the API, so they share the review queue.")
    if not s.slack_webhook_url:
        raise SystemExit("Set SLACK_WEBHOOK_URL in .env.")
    result = AskResult(question="DEMO: What was Apple's revenue in fiscal 2025?",
                       answer="DEMO: $416.2 billion (no source attached, so it was held)", found=True)
    review_id = f"demo-{uuid.uuid4().hex[:8]}"
    build_state(s.state_backend, s.database_url).put_review(review_id, result.model_dump(mode="json"))
    sent = notify_review(s.slack_webhook_url, review_id, result, review_reasons(result))
    print(f"review {review_id} queued; Slack message {'sent' if sent else 'NOT sent'}")


if __name__ == "__main__":
    main()
