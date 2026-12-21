import time
from datetime import date

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from sec_research_agent import api  # noqa: E402
from sec_research_agent.mcp_gateway import hash_token, new_approver_key  # noqa: E402
from sec_research_agent.models import AskResult, Citation  # noqa: E402
from sec_research_agent.state import MemoryState  # noqa: E402

SOURCE = Citation(
    source_id="F1", kind="fact", company="AAPL", form="10-K", filing_date=date(2024, 11, 1),
    url="https://www.sec.gov/", snippet="Revenue",
)


class FakeAgent:
    def __init__(self):
        self.calls = []
        self.cited = True

    def ask(self, question, history=None):
        self.calls.append((question, history))
        citations = [SOURCE] if self.cited else []
        return AskResult(question=question, answer=f"answer {len(self.calls)}", found=True, citations=citations)


@pytest.fixture
def client():
    agent, state = FakeAgent(), MemoryState()
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    api.app.dependency_overrides[api.get_state] = lambda: state
    yield TestClient(api.app), agent
    api.app.dependency_overrides.clear()
    api.settings.api_key = ""
    api.settings.rate_limit_per_minute = 20
    api.settings.review_low_confidence = True
    api.settings.slack_webhook_url = ""
    api.settings.slack_signing_secret = ""
    api.settings.mcp_approvers = ""
    api.settings.mcp_approver_keys = ""


def test_health_and_request_id(client):
    c, _ = client
    resp = c.get("/health")
    assert resp.json() == {"status": "ok"}
    assert resp.headers["X-Request-ID"]


def test_ask_and_cache(client):
    c, agent = client
    first = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()
    second = c.post("/ask", json={"question": "apple  revenue 2024?"}).json()
    assert first["answer"] == second["answer"] == "answer 1"
    assert len(agent.calls) == 1


def test_session_memory(client):
    c, agent = client
    sid = "a1b2c3d4e5f60718"
    c.post("/ask", json={"question": "Apple revenue 2024?", "session_id": sid})
    c.post("/ask", json={"question": "And 2023?", "session_id": sid})
    assert agent.calls[1][1] == [("Apple revenue 2024?", "answer 1")]


def test_rejects_guessable_session_ids(client):
    c, _ = client
    assert c.post("/ask", json={"question": "Apple revenue 2024?", "session_id": "s1"}).status_code == 422
    assert c.post("/ask", json={"question": "Apple revenue 2024?", "session_id": "x" * 16 + "!"}).status_code == 422


def test_validation_and_rate_limit(client):
    c, _ = client
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    api.settings.rate_limit_per_minute = 2
    codes = [c.post("/ask", json={"question": f"question {i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_api_key(client):
    c, _ = client
    api.settings.api_key = "secret"
    assert c.post("/ask", json={"question": "Apple revenue?"}).status_code == 401
    assert c.post("/ask", json={"question": "Apple revenue?"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/ask", json={"question": "Apple revenue?"}, headers={"X-API-Key": "secret"}).status_code == 200


def test_unsourced_answer_waits_for_a_reviewer(client):
    c, agent = client
    agent.cited = False
    waiting = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()
    assert waiting["status"] == "pending_review" and waiting["answer"] != "answer 1"
    assert waiting["review_reasons"] == ["answer has no sources"]
    review_id = waiting["review_id"]
    assert [r["id"] for r in c.get("/reviews").json()] == [review_id]
    assert c.get(f"/reviews/{review_id}").json()["status"] == "pending_review"

    approved = c.post(f"/reviews/{review_id}", json={"approve": True}).json()
    assert approved["status"] == "answered" and approved["answer"] == "answer 1"
    assert c.get(f"/reviews/{review_id}").json()["answer"] == "answer 1"
    assert c.post(f"/reviews/{review_id}", json={"approve": False}).status_code == 409
    assert c.get("/reviews").json() == []
    # the approved answer is cached, so asking again doesn't start a new review
    assert c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["answer"] == "answer 1"
    assert len(agent.calls) == 1


def test_rejected_answer_is_never_shown(client):
    c, agent = client
    agent.cited = False
    review_id = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["review_id"]
    result = c.post(f"/reviews/{review_id}", json={"approve": False, "note": "wrong year"}).json()
    assert result["status"] == "rejected" and "answer 1" not in result["answer"]
    assert c.get("/reviews/unknown").status_code == 404
    assert c.post("/reviews/unknown", json={"approve": True}).status_code == 404


def test_review_can_be_switched_off(client):
    c, agent = client
    agent.cited = False
    api.settings.review_low_confidence = False
    assert c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["status"] == "answered"


def test_held_answer_notifies_slack(client, monkeypatch):
    c, agent = client
    agent.cited = False
    sent = []
    monkeypatch.setattr(api, "notify_review", lambda url, rid, result, reasons: sent.append((url, rid, reasons)))
    api.settings.slack_webhook_url = "https://hooks.slack.test/x"
    review_id = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["review_id"]
    assert sent == [("https://hooks.slack.test/x", review_id, ["answer has no sources"])]
    agent.cited = True
    c.post("/ask", json={"question": "Microsoft revenue 2024?"})
    assert len(sent) == 1  # sourced answers don't notify anyone


def slack_click(c, review_id, action="review_approve", secret="shh", ts=None, signature=None):
    import hashlib
    import hmac
    import json
    import time
    from urllib.parse import quote

    payload = {"type": "block_actions", "user": {"username": "maya", "id": "U_MAYA"},
               "response_url": "https://hooks.slack.com/actions/T/1/x",
               "actions": [{"action_id": action, "value": review_id}]}
    body = ("payload=" + quote(json.dumps(payload))).encode()
    ts = str(ts or int(time.time()))
    sig = signature or "v0=" + hmac.new(secret.encode(), f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    return c.post("/slack/actions", content=body, headers={
        "Content-Type": "application/x-www-form-urlencoded",
        "X-Slack-Request-Timestamp": ts, "X-Slack-Signature": sig})


def test_slack_approve_button(client, monkeypatch):
    c, agent = client
    agent.cited = False
    api.settings.slack_signing_secret = "shh"
    updates = []
    monkeypatch.setattr(api, "_update_slack_message", lambda url, text: updates.append(text))
    review_id = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["review_id"]

    assert slack_click(c, review_id).status_code == 200
    assert c.get(f"/reviews/{review_id}").json()["answer"] == "answer 1"
    assert updates == [f"Approved by maya: review `{review_id}`"]

    slack_click(c, review_id, "review_reject")  # a second click, e.g. another reviewer
    assert "already reviewed" in updates[-1]
    assert c.get(f"/reviews/{review_id}").json()["answer"] == "answer 1"  # first decision stands


def test_slack_reject_button(client, monkeypatch):
    c, agent = client
    agent.cited = False
    api.settings.slack_signing_secret = "shh"
    monkeypatch.setattr(api, "_update_slack_message", lambda url, text: None)
    review_id = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["review_id"]
    slack_click(c, review_id, "review_reject")
    assert c.get(f"/reviews/{review_id}").json()["status"] == "rejected"


def test_slack_rejects_forged_and_replayed_clicks(client, monkeypatch):
    import time

    c, agent = client
    agent.cited = False
    api.settings.slack_signing_secret = "shh"
    monkeypatch.setattr(api, "_update_slack_message", lambda url, text: None)
    review_id = c.post("/ask", json={"question": "Apple revenue 2024?"}).json()["review_id"]

    assert slack_click(c, review_id, secret="guessed").status_code == 401
    assert slack_click(c, review_id, ts=int(time.time()) - 600).status_code == 401  # replayed
    assert slack_click(c, review_id, signature="v0=00").status_code == 401
    assert c.get(f"/reviews/{review_id}").json()["status"] == "pending_review"  # nothing changed


def test_slack_buttons_off_without_signing_secret(client):
    c, _ = client
    assert slack_click(c, "r1").status_code == 404


def test_slack_payload_without_a_value_is_ignored(client):
    import json
    from urllib.parse import quote

    from sec_research_agent.slack import parse_action

    body = ("payload=" + quote(json.dumps({"type": "block_actions", "actions": [{"action_id": "review_approve"}]}))).encode()
    assert parse_action(body) is None


# ---- MCP approvals ---------------------------------------------------------------------------------

def mcp_request(c):
    state = api.app.dependency_overrides[api.get_state]()
    return state, state.put_approval("a1b2c3", "data-eng", "ingest_company", {"company": "NVDA", "form": "10-K", "limit": 2},
                              time.time())


def test_mcp_approval_endpoints(client):
    c, _ = client
    state, _ = mcp_request(c)
    ops_key, data_key = new_approver_key(), new_approver_key()
    api.settings.mcp_approvers = "ops-lead:U_OPS,data-eng:U_DATA"
    api.settings.mcp_approver_keys = f"ops-lead:{hash_token(ops_key)},data-eng:{hash_token(data_key)}"
    ops, data = {"X-Approver-Key": ops_key}, {"X-Approver-Key": data_key}
    # without a key, naming an approver in the body gets nowhere; a key nobody was given neither
    assert c.post("/mcp/approvals/a1b2c3", json={"approve": True, "by": "ops-lead"}).status_code == 403
    assert c.post("/mcp/approvals/a1b2c3", json={"approve": True},
                  headers={"X-Approver-Key": "apr_guessed"}).status_code == 403
    assert [a["id"] for a in c.get("/mcp/approvals").json()] == ["a1b2c3"]
    r = c.post("/mcp/approvals/a1b2c3", json={"approve": True}, headers=data)
    assert r.status_code == 403  # can't approve your own request
    r = c.post("/mcp/approvals/a1b2c3", json={"approve": True, "note": "ok"}, headers=ops)
    assert r.status_code == 200 and r.json()["status"] == "approved" and r.json()["approver"] == "ops-lead"
    assert c.post("/mcp/approvals/a1b2c3", json={"approve": False}, headers=ops).status_code == 409
    assert c.post("/mcp/approvals/nope", json={"approve": True}, headers=ops).status_code == 404
    assert c.get("/mcp/approvals").json() == []
    assert [e["outcome"] for e in c.get("/mcp/audit").json()][:4] == [
        "approved", "denied:self_approval", "denied:not_an_approver", "denied:not_an_approver"]


def test_mcp_approvals_need_the_api_key(client):
    c, _ = client
    api.settings.api_key = "secret"
    assert c.get("/mcp/approvals").status_code == 401
    assert c.post("/mcp/approvals/x", json={"approve": True}).status_code == 401
    assert c.get("/mcp/audit").status_code == 401


def test_slack_button_approves_an_mcp_request(client, monkeypatch):
    c, _ = client
    state, _ = mcp_request(c)
    api.settings.slack_signing_secret = "shh"
    api.settings.mcp_approvers = "ops-lead:U_MAYA"
    updates = []
    monkeypatch.setattr(api, "_update_slack_message", lambda url, text: updates.append(text))
    assert slack_click(c, "a1b2c3", "mcp_approve").status_code == 200
    assert state.get_approval("a1b2c3")["status"] == "approved"
    assert state.get_approval("a1b2c3")["approver"] == "ops-lead"  # from the Slack id, not the display name
    assert "Approved by maya: MCP request `a1b2c3`" in updates[0]
    slack_click(c, "a1b2c3", "mcp_reject")  # second click changes nothing
    assert state.get_approval("a1b2c3")["status"] == "approved"
    assert "already approved" in updates[1]


def test_slack_click_from_someone_not_on_the_approver_list(client, monkeypatch):
    c, _ = client
    state, _ = mcp_request(c)
    api.settings.slack_signing_secret = "shh"
    api.settings.mcp_approvers = "ops-lead:U_OPS"
    updates = []
    monkeypatch.setattr(api, "_update_slack_message", lambda url, text: updates.append(text))
    assert slack_click(c, "a1b2c3", "mcp_approve").status_code == 200
    assert state.get_approval("a1b2c3")["status"] == "pending"
    assert "approver list" in updates[0]
