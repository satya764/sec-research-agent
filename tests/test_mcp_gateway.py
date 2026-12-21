import json
import os

import pytest

from sec_research_agent.mcp_gateway import (
    Denied,
    Gateway,
    Principal,
    hash_token,
    new_approver_key,
    new_token,
    parse_approver_keys,
    parse_approvers,
    parse_limits,
    parse_tokens,
)
from sec_research_agent.state import MemoryState

READER, ADMIN, OPS = new_token(), new_token(), new_token()
TOKENS = {
    hash_token(READER): Principal("analyst", frozenset({"filings:read", "financials:read"})),
    hash_token(ADMIN): Principal("data-eng", frozenset({"filings:read", "ingest"}), "U_DATA"),
    hash_token(OPS): Principal("ops-lead", frozenset({"ingest"}), "U_OPS"),
}
APPROVERS = {"ops-lead": "U_OPS", "data-eng": "U_DATA", "satya": "U_DATA", "http-only": None}
INGEST = {"company": "NVDA", "form": "10-K", "limit": 2}
OPS_KEY, SATYA_KEY = new_approver_key(), new_approver_key()
APPROVER_KEYS = {hash_token(OPS_KEY): "ops-lead", hash_token(SATYA_KEY): "satya"}


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def make(limits=None, notify=None, state=None, approvers=APPROVERS, approver_keys=APPROVER_KEYS):
    clock = Clock()
    gw = Gateway(state or MemoryState(), TOKENS, limits or {"*": 60}, notify=notify, approvers=approvers,
                 approver_keys=approver_keys, approval_hours=24, clock=clock)
    return gw, clock


def echo(**kwargs):
    return json.dumps({"ok": True, **kwargs})


def outcomes(gw):
    return [e["outcome"] for e in reversed(gw.state.audit_log(100))]


def test_parse_tokens_and_limits():
    spec = json.dumps([{"name": "a", "sha256": "AB12", "scopes": ["filings:read", "ask"]}])
    assert parse_tokens(spec) == {"ab12": Principal("a", frozenset({"filings:read", "ask"}))}
    assert parse_tokens("") == {}
    with pytest.raises(ValueError, match="unknown scopes"):
        parse_tokens(json.dumps([{"name": "a", "sha256": "x", "scopes": ["admin"]}]))
    with pytest.raises(ValueError, match="slack_user"):
        parse_tokens(json.dumps([{"name": "a", "sha256": "x", "scopes": ["ingest"]}]))
    with_id = parse_tokens(json.dumps([{"name": "a", "sha256": "x", "scopes": ["ingest"], "slack_user": "U1"}]))
    assert with_id["x"].slack_user == "U1"
    assert parse_approvers("ops-lead:U1, http-only") == {"ops-lead": "U1", "http-only": None}
    assert parse_approvers("") == {}
    assert parse_limits("ask=10, ingest_company=2") == {"ask": 10, "ingest_company": 2, "*": 60}
    assert parse_limits("*=5")["*"] == 5


def test_tokens_are_never_stored_or_logged():
    gw, _ = make()
    gw.call(READER, "search_filings", {"query": "risk"}, echo)
    gw.call("mcp_wrong", "search_filings", {"query": "risk"}, echo)
    log = json.dumps(gw.state.audit_log(100))
    assert READER not in log and "mcp_wrong" not in log


def test_unknown_token_is_refused_and_logged():
    gw, _ = make()
    out = json.loads(gw.call("mcp_nope", "search_filings", {"query": "x"}, echo))
    assert out["code"] == "unauthenticated"
    out = json.loads(gw.call(None, "search_filings", {"query": "x"}, echo))
    assert out["code"] == "unauthenticated"
    assert outcomes(gw) == ["denied:unauthenticated", "denied:unauthenticated"]
    assert gw.state.audit_log(1)[0]["principal"] == "unknown"


def test_scope_decides_which_tools_a_token_can_use():
    gw, _ = make()
    assert json.loads(gw.call(READER, "get_financial_data", {"company": "AAPL", "metric": "revenue"}, echo))["ok"]
    denied = json.loads(gw.call(READER, "ask", {"question": "q"}, echo))
    assert denied["code"] == "forbidden" and "ask scope" in denied["error"]
    assert json.loads(gw.call(READER, "ingest_company", INGEST, echo))["code"] == "forbidden"
    assert json.loads(gw.call(READER, "calculator", {"expression": "1+1"}, echo))["ok"]  # any valid token
    assert outcomes(gw) == ["ok", "denied:forbidden", "denied:forbidden", "ok"]


def test_allowed_calls_are_logged_with_args_and_time():
    gw, _ = make()
    gw.call(READER, "search_filings", {"query": "supply chain", "company": "AAPL"}, echo)
    entry = gw.state.audit_log(1)[0]
    assert (entry["principal"], entry["tool"], entry["outcome"]) == ("analyst", "search_filings", "ok")
    assert entry["args"] == {"query": "supply chain", "company": "AAPL"}
    assert isinstance(entry["ms"], int)


def test_tool_errors_are_logged_not_raised():
    gw, _ = make()

    def boom(**_):
        raise RuntimeError("SEC is down")

    out = json.loads(gw.call(READER, "search_filings", {"query": "x"}, boom))
    assert out["code"] == "tool_error"
    assert gw.state.audit_log(1)[0]["detail"] == "RuntimeError: SEC is down"


def test_rate_limit_is_per_token_and_tool():
    gw, _ = make(limits={"search_filings": 2, "*": 60})
    for _ in range(2):
        assert "ok" in gw.call(READER, "search_filings", {"query": "x"}, echo)
    assert json.loads(gw.call(READER, "search_filings", {"query": "x"}, echo))["code"] == "rate_limited"
    assert "ok" in gw.call(READER, "get_financial_data", {"company": "A", "metric": "revenue"}, echo)  # other tool
    assert "ok" in gw.call(ADMIN, "search_filings", {"query": "x"}, echo)  # other token
    assert "denied:rate_limited" in outcomes(gw)


def test_ingest_waits_for_approval_and_does_not_run():
    ran, notified = [], []
    gw, _ = make(notify=notified.append)
    out = json.loads(gw.call(ADMIN, "ingest_company", INGEST, lambda **a: ran.append(a) or "{}"))
    assert out["status"] == "pending_approval"
    assert ran == []
    assert notified[0]["id"] == out["approval_id"] and notified[0]["args"] == INGEST
    assert gw.state.audit_log(1)[0]["outcome"] == "pending_approval"
    assert json.loads(gw.run_approved(ADMIN, out["approval_id"], {"ingest_company": echo}))["code"] == "not_approved"


def test_invalid_arguments_never_reach_a_reviewer():
    notified = []
    gw, _ = make(notify=notified.append)

    def check(args):
        if args["limit"] > 5:
            raise ValueError("limit must be 1 to 5")

    out = json.loads(gw.call(ADMIN, "ingest_company", {**INGEST, "limit": 500}, echo, validate=check))
    assert out["code"] == "invalid" and notified == []


def test_approved_request_runs_once_with_the_approved_arguments():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    assert gw.decide(approval_id, True, "ops-lead", "ok for the demo")["status"] == "approved"

    calls = []
    runner = {"ingest_company": lambda **a: calls.append(a) or json.dumps({"chunks_stored": 42})}
    assert json.loads(gw.run_approved(ADMIN, approval_id, runner)) == {"chunks_stored": 42}
    assert calls == [INGEST]  # exactly what was approved
    assert json.loads(gw.run_approved(ADMIN, approval_id, runner))["code"] == "not_approved"  # now done
    assert len(calls) == 1
    done = gw.state.get_approval(approval_id)
    assert done["status"] == "done" and done["result"] == {"chunks_stored": 42} and done["approver"] == "ops-lead"
    assert outcomes(gw) == ["pending_approval", "approved", "ok"]


def test_failed_run_is_recorded():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    gw.decide(approval_id, True, "ops-lead")

    def boom(**_):
        raise RuntimeError("EDGAR timeout")

    assert json.loads(gw.run_approved(ADMIN, approval_id, {"ingest_company": boom}))["code"] == "tool_error"
    assert gw.state.get_approval(approval_id)["status"] == "failed"


def test_nobody_approves_their_own_request():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    with pytest.raises(Denied, match="own request"):
        gw.decide(approval_id, True, "data-eng")
    assert gw.state.get_approval(approval_id)["status"] == "pending"
    assert "denied:self_approval" in outcomes(gw)


def test_only_listed_approvers_can_decide():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    with pytest.raises(Denied, match="approver list"):
        gw.decide(approval_id, True, "random-person")  # HTTP: not on the list
    with pytest.raises(Denied, match="approver list"):
        gw.decide(approval_id, True, None, slack_user="U_SOMEONE")  # Slack: anyone else in the channel
    with pytest.raises(Denied, match="approver list"):
        gw.decide(approval_id, True, "ops-lead", slack_user="U_SOMEONE")  # a claimed name doesn't count
    assert gw.state.get_approval(approval_id)["status"] == "pending"
    assert outcomes(gw).count("denied:not_an_approver") == 3
    assert gw.decide(approval_id, True, None, slack_user="U_OPS")["approver"] == "ops-lead"


def test_self_approval_is_caught_by_slack_id_not_name():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    # data-eng is also on the approver list as "satya", with the same Slack id
    with pytest.raises(Denied, match="own request"):
        gw.decide(approval_id, True, None, slack_user="U_DATA")
    with pytest.raises(Denied, match="own request"):
        gw.decide(approval_id, True, "satya")  # over HTTP, under the other name
    assert gw.state.get_approval(approval_id)["status"] == "pending"


def test_nobody_can_approve_without_an_approver_list():
    gw, _ = make(approvers={})
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    with pytest.raises(Denied, match="approver list"):
        gw.decide(approval_id, True, "ops-lead")


def test_http_only_approver_cannot_approve_from_slack():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    assert gw.decide(approval_id, True, "http-only")["status"] == "approved"


def test_rejected_request_never_runs():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    gw.decide(approval_id, False, "ops-lead", "not this quarter")
    out = json.loads(gw.run_approved(ADMIN, approval_id, {"ingest_company": echo}))
    assert out["code"] == "not_approved" and out["status"] == "rejected"
    with pytest.raises(Denied, match="already rejected"):
        gw.decide(approval_id, True, "http-only")


def test_requests_expire():
    gw, clock = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    clock.now += 25 * 3600
    assert json.loads(gw.status(ADMIN, approval_id))["status"] == "expired"
    with pytest.raises(Denied, match="expired"):
        gw.decide(approval_id, True, "ops-lead")
    assert gw.state.get_approval(approval_id)["status"] == "expired"


def test_only_the_requester_can_run_or_see_a_request():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    gw.decide(approval_id, True, "ops-lead")
    assert json.loads(gw.run_approved(OPS, approval_id, {"ingest_company": echo}))["code"] == "not_found"
    assert json.loads(gw.status(READER, approval_id))["code"] == "not_found"
    assert json.loads(gw.status(ADMIN, approval_id))["status"] == "approved"


def test_scope_removed_after_approval_blocks_the_run():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    gw.decide(approval_id, True, "ops-lead")
    gw.tokens = {**TOKENS, hash_token(ADMIN): Principal("data-eng", frozenset({"filings:read"}))}  # ingest revoked
    assert json.loads(gw.run_approved(ADMIN, approval_id, {"ingest_company": echo}))["code"] == "forbidden"


def test_slack_outage_does_not_lose_the_request():
    def down(approval):
        raise ConnectionError("slack is down")

    gw, _ = make(notify=down)
    out = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))
    assert gw.state.get_approval(out["approval_id"])["status"] == "pending"
    assert "notify_failed" in outcomes(gw)


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="needs TEST_DATABASE_URL (a scratch Postgres)")
def test_postgres_audit_log_is_append_only_and_runs_once():
    import psycopg

    from sec_research_agent.state import PostgresState

    url = os.environ["TEST_DATABASE_URL"]
    gw, _ = make(state=PostgresState(url))
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    gw.decide(approval_id, True, "ops-lead")
    assert json.loads(gw.run_approved(ADMIN, approval_id, {"ingest_company": echo}))["ok"]
    assert json.loads(gw.run_approved(ADMIN, approval_id, {"ingest_company": echo}))["code"] == "not_approved"
    assert gw.state.get_approval(approval_id)["args"] == INGEST

    with psycopg.connect(url, autocommit=True) as conn:
        for sql in ("UPDATE mcp_audit SET outcome = 'ok'", "DELETE FROM mcp_audit", "TRUNCATE mcp_audit"):
            with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
                conn.execute(sql)


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="needs TEST_DATABASE_URL (a scratch Postgres)")
def test_locked_down_app_role_can_append_but_never_change_the_audit_log():
    from urllib.parse import urlsplit, urlunsplit

    import psycopg

    from sec_research_agent.state import PostgresState, lock_down

    admin = os.environ["TEST_DATABASE_URL"]
    lock_down(admin, "sec_app_test", "pw-test")
    parts = urlsplit(admin)
    app = urlunsplit(parts._replace(netloc="sec_app_test:pw-test@" + parts.netloc.rsplit("@", 1)[-1]))

    gw, _ = make(state=PostgresState(app))  # no DDL as the app role, and no owner warning
    gw.call(READER, "search_filings", {"query": "x"}, echo)
    assert gw.state.audit_log(1)[0]["tool"] == "search_filings"
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    assert gw.decide(approval_id, True, "ops-lead")["status"] == "approved"  # working tables stay writable

    with psycopg.connect(app, autocommit=True) as conn:
        for sql in ("UPDATE mcp_audit SET outcome = 'ok'", "DELETE FROM mcp_audit", "TRUNCATE mcp_audit",
                    "DROP TRIGGER mcp_audit_no_update_delete ON mcp_audit",
                    "ALTER TABLE mcp_audit DISABLE TRIGGER ALL", "DROP TABLE mcp_audit",
                    "CREATE TABLE sneaky (id int)"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(sql)


# ---- approving over the HTTP API: the approver comes from their own key, never from the request --------

def test_parse_approver_keys():
    spec = f"ops-lead:{'AB' * 32}, satya:{'cd' * 32}"
    assert parse_approver_keys(spec, APPROVERS) == {"ab" * 32: "ops-lead", "cd" * 32: "satya"}
    assert parse_approver_keys("", APPROVERS) == {}
    with pytest.raises(ValueError, match="not on MCP_APPROVERS"):
        parse_approver_keys(f"intern:{'ab' * 32}", APPROVERS)
    with pytest.raises(ValueError, match="no sha256"):
        parse_approver_keys("ops-lead", APPROVERS)
    with pytest.raises(ValueError, match="share an approver key"):
        parse_approver_keys(f"ops-lead:{'ab' * 32},satya:{'ab' * 32}", APPROVERS)


def test_http_approver_is_whoever_owns_the_key():
    gw, _ = make()
    approval_id = json.loads(gw.call(ADMIN, "ingest_company", INGEST, echo))["approval_id"]
    assert gw.approver_for_key(None) is None
    assert gw.approver_for_key("apr_guessed") is None
    assert gw.approver_for_key(OPS) is None  # an MCP token is not an approver key
    for key in (None, "apr_guessed"):  # no key, or one nobody was given: refused and logged
        with pytest.raises(Denied, match="approver list"):
            gw.decide(approval_id, True, gw.approver_for_key(key))
    # satya owns the data-eng token (same Slack id), so his key can't approve data-eng's request
    with pytest.raises(Denied, match="own request"):
        gw.decide(approval_id, True, gw.approver_for_key(SATYA_KEY))
    assert gw.state.get_approval(approval_id)["status"] == "pending"
    decided = gw.decide(approval_id, True, gw.approver_for_key(OPS_KEY), "ok")
    assert decided["status"] == "approved" and decided["approver"] == "ops-lead"
    assert outcomes(gw) == ["pending_approval", "denied:not_an_approver", "denied:not_an_approver",
                            "denied:self_approval", "approved"]
