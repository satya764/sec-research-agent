import httpx

from sec_research_agent.models import AskResult
from sec_research_agent.notify import notify_review

RESULT = AskResult(question="Apple revenue 2024?", answer="$391.0 billion", found=True)


class FakePost:
    def __init__(self, status=200):
        self.status, self.calls = status, []

    def __call__(self, url, json, timeout):
        self.calls.append((url, json))
        return httpx.Response(self.status, request=httpx.Request("POST", url))


def test_sends_question_reasons_and_review_id():
    post = FakePost()
    assert notify_review("https://hooks.slack.test/x", "r1", RESULT, ["answer has no sources"], post=post)
    url, payload = post.calls[0]
    assert url == "https://hooks.slack.test/x"
    for part in ("`r1`", "Apple revenue 2024?", "answer has no sources", "$391.0 billion", "POST /reviews/r1"):
        assert part in payload["text"]


def test_no_webhook_sends_nothing():
    post = FakePost()
    assert not notify_review("", "r1", RESULT, ["answer has no sources"], post=post)
    assert post.calls == []


def test_slack_failure_never_raises():
    assert not notify_review("https://hooks.slack.test/x", "r1", RESULT, ["x"], post=FakePost(status=500))


def test_message_has_approve_and_reject_buttons():
    post = FakePost()
    notify_review("https://hooks.slack.test/x", "r1", RESULT, ["answer has no sources"], post=post)
    buttons = post.calls[0][1]["blocks"][1]["elements"]
    assert [(b["action_id"], b["value"]) for b in buttons] == [("review_approve", "r1"), ("review_reject", "r1")]
