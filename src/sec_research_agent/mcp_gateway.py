"""Every MCP tool call goes through here: who is calling, are they allowed, are they over their limit,
does a person need to approve it first. Every decision, allowed or not, lands in the audit log.

    token  -> principal (name + scopes)      unknown token: refused
    tool   -> scope it needs                 missing scope: refused
    rate   -> calls per minute per token+tool over the limit: refused
    ingest -> approval request               runs only after an approver (MCP_APPROVERS) who isn't the
                                             requester approves it, once, with the arguments that were
                                             approved (they can't be swapped later)

Who is the same person is decided by Slack user id, not by display name: every token that can request an
approval carries its owner's Slack id, and every approver is listed with theirs. Over the HTTP API an approver
is known only by their own approver key (MCP_APPROVER_KEYS), never by a name typed into the request.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# The scope each tool needs. None = any valid token.
SCOPES: dict[str, str | None] = {
    "search_filings": "filings:read",
    "get_financial_data": "financials:read",
    "calculator": None,
    "ask": "ask",
    "ingest_company": "ingest",
}
ALL_SCOPES = sorted({s for s in SCOPES.values() if s})
NEEDS_APPROVAL = {"ingest_company"}  # writes to the database and costs money (downloads + embeddings)


@dataclass(frozen=True)
class Principal:
    name: str
    scopes: frozenset[str]
    slack_user: str | None = None  # the owner's Slack user id (U...), to catch self-approval from Slack


def new_token() -> str:
    return "mcp_" + secrets.token_urlsafe(32)


def new_approver_key() -> str:
    return "apr_" + secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def parse_tokens(spec: str) -> dict[str, Principal]:
    """MCP_TOKENS: [{"name": "analyst-desktop", "sha256": "...", "scopes": ["filings:read"]},
                    {"name": "data-eng", "sha256": "...", "scopes": ["ingest"], "slack_user": "U0123ABC"}]"""
    if not spec.strip():
        return {}
    out = {}
    for item in json.loads(spec):
        unknown = set(item["scopes"]) - set(ALL_SCOPES)
        if unknown:
            raise ValueError(f"token {item['name']!r} has unknown scopes {sorted(unknown)}; known: {ALL_SCOPES}")
        slack_user = item.get("slack_user") or None
        if "ingest" in item["scopes"] and not slack_user:
            # without it, the requester could approve their own request from Slack under another name
            raise ValueError(f"token {item['name']!r} has the ingest scope, so it needs its owner's slack_user id")
        out[item["sha256"].lower()] = Principal(item["name"], frozenset(item["scopes"]), slack_user)
    return out


def parse_approvers(spec: str) -> dict[str, str | None]:
    """MCP_APPROVERS: 'ops-lead:U0123ABC,security-lead:U0456DEF' -> name -> Slack user id.
    A name without an id can approve over the HTTP API but not from Slack. Empty = nobody can approve."""
    approvers = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, slack_user = part.partition(":")
        approvers[name.strip()] = slack_user.strip() or None
    return approvers


def parse_approver_keys(spec: str, approvers: dict[str, str | None]) -> dict[str, str]:
    """MCP_APPROVER_KEYS: 'ops-lead:<sha256>,security-lead:<sha256>' -> sha256 -> approver name.
    Each approver gets their own key for the HTTP API, so who decided comes from the key, not from the request.
    Only hashes are stored, and every name must be on MCP_APPROVERS."""
    keys: dict[str, str] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, digest = part.partition(":")
        name, digest = name.strip(), digest.strip().lower()
        if not digest:
            raise ValueError(f"approver key for {name!r} has no sha256 (make one: sec-agent mcp-approver-key {name})")
        if name not in approvers:
            raise ValueError(f"approver key for {name!r}, who is not on MCP_APPROVERS")
        if digest in keys:
            raise ValueError(f"{keys[digest]!r} and {name!r} share an approver key; each approver needs their own")
        keys[digest] = name
    return keys


def parse_limits(spec: str) -> dict[str, int]:
    """'ask=10,ingest_company=2,*=60' -> {'ask': 10, 'ingest_company': 2, '*': 60}"""
    limits = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        tool, _, n = part.partition("=")
        limits[tool.strip()] = int(n)
    limits.setdefault("*", 60)
    return limits


def _short(args: dict) -> dict:
    """What goes in the audit log: the arguments, with long values cut."""
    return {k: (v[:500] if isinstance(v, str) else v) for k, v in args.items()}


def _err(code: str, message: str, **extra) -> str:
    return json.dumps({"error": message, "code": code, **extra})


class Denied(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Gateway:
    def __init__(
        self,
        state,
        tokens: dict[str, Principal],
        limits: dict[str, int],
        notify: Callable[[dict], Any] | None = None,
        approvers: dict[str, str | None] | None = None,
        approver_keys: dict[str, str] | None = None,
        approval_hours: float = 24,
        clock: Callable[[], float] = time.time,
    ):
        self.state = state
        self.tokens = tokens
        self.limits = limits
        self.notify = notify
        self.approvers = approvers or {}
        self.approver_keys = approver_keys or {}
        self.ttl = approval_hours * 3600
        self.clock = clock

    # ---- the checks ---------------------------------------------------------

    def authenticate(self, token: str | None) -> Principal:
        principal = self.tokens.get(hash_token(token)) if token else None
        if principal is None:
            raise Denied("unauthenticated", "Missing or unknown MCP token (set SEC_MCP_TOKEN for this client).")
        return principal

    def _authorize(self, principal: Principal, tool: str) -> None:
        if tool not in SCOPES:
            raise Denied("unknown_tool", f"Unknown tool {tool}.")
        scope = SCOPES[tool]
        if scope and scope not in principal.scopes:
            raise Denied("forbidden", f"Token {principal.name!r} does not have the {scope} scope needed for {tool}.")
        limit = self.limits.get(tool, self.limits["*"])
        if not self.state.allow(f"mcp:{principal.name}:{tool}", limit):
            raise Denied("rate_limited", f"Over the limit of {limit} {tool} calls a minute. Try again shortly.")

    # ---- tool calls ---------------------------------------------------------

    def call(
        self,
        token: str | None,
        tool: str,
        args: dict,
        fn: Callable[..., str],
        validate: Callable[[dict], None] | None = None,
    ) -> str:
        """Run fn(**args) if this token may, or queue it for approval. Always returns a JSON string."""
        started = time.perf_counter()
        who = "unknown"
        try:
            principal = self.authenticate(token)
            who = principal.name
            self._authorize(principal, tool)
            if validate:
                validate(args)
        except Denied as err:
            self.state.audit(who, tool, _short(args), "denied:" + err.code, str(err))
            return _err(err.code, str(err))
        except ValueError as err:
            self.state.audit(who, tool, _short(args), "invalid", str(err))
            return _err("invalid", str(err))

        if tool in NEEDS_APPROVAL:
            return self._request_approval(principal, tool, args)
        return self._run(principal.name, tool, args, fn, started)

    def _run(self, who: str, tool: str, args: dict, fn: Callable[..., str], started: float,
             approval_id: str | None = None) -> str:
        try:
            out = fn(**args)
        except Exception as err:  # the caller gets the error; the audit log keeps it
            ms = round((time.perf_counter() - started) * 1000)
            self.state.audit(who, tool, _short(args), "error", f"{type(err).__name__}: {err}", approval_id, ms)
            return _err("tool_error", f"{type(err).__name__}: {err}")
        ms = round((time.perf_counter() - started) * 1000)
        failed = isinstance(out, str) and out.startswith('{"error"')
        self.state.audit(who, tool, _short(args), "error" if failed else "ok", None, approval_id, ms)
        return out

    # ---- approvals ----------------------------------------------------------

    def _request_approval(self, principal: Principal, tool: str, args: dict) -> str:
        approval = self.state.put_approval(uuid.uuid4().hex[:16], principal.name, tool, args, self.clock())
        self.state.audit(principal.name, tool, _short(args), "pending_approval", None, approval["id"])
        if self.notify:
            try:
                self.notify(approval)
            except Exception as err:  # a Slack outage must not lose the request; it is still in the queue
                self.state.audit(principal.name, tool, _short(args), "notify_failed", str(err), approval["id"])
        return json.dumps({
            "status": "pending_approval", "approval_id": approval["id"],
            "message": f"{tool} needs a person's approval. When it's approved, call run_approved with this id.",
        })

    def _expired(self, approval: dict) -> bool:
        return self.clock() - approval["created"] > self.ttl

    def approver_for_key(self, key: str | None) -> str | None:
        """The approver an HTTP approver key belongs to. None for a missing or unknown key, which decide refuses."""
        return self.approver_keys.get(hash_token(key)) if key else None

    def _approver(self, name: str | None, slack_user: str | None) -> str:
        """The approver's name from MCP_APPROVERS. From Slack only the clicker's user id counts, since
        display names can be changed by anyone; over the HTTP API the name must be on the list."""
        if slack_user:
            name = next((n for n, uid in self.approvers.items() if uid == slack_user), None)
        if not name or name not in self.approvers:
            raise Denied("not_an_approver", "Not on the approver list (MCP_APPROVERS), so this can't be approved here.")
        return name

    def _same_person(self, approver: str, requester: str) -> bool:
        if approver == requester:
            return True
        requester_slack = next((p.slack_user for p in self.tokens.values() if p.name == requester), None)
        return bool(requester_slack) and self.approvers.get(approver) == requester_slack

    def decide(self, approval_id: str, approve: bool, approver: str | None, note: str | None = None,
               slack_user: str | None = None) -> dict:
        """Approve or reject a pending request. Raises Denied with a reason if it can't be decided.
        approver: over the HTTP API, the name approver_for_key found for the caller's key (never a name from
        the request). slack_user: the clicker's Slack user id."""
        who = approver or (f"slack:{slack_user}" if slack_user else "unknown")
        approval = self.state.get_approval(approval_id)
        if approval is None:
            raise Denied("not_found", "Unknown approval id.")
        if approval["status"] == "pending" and self._expired(approval):
            self.state.set_approval_status(approval_id, "pending", "expired", decided=self.clock())
            self.state.audit(who, approval["tool"], approval["args"], "expired", None, approval_id)
            raise Denied("expired", "This request expired before anyone decided on it.")
        try:
            approver = self._approver(approver, slack_user)
        except Denied as err:
            self.state.audit(who, approval["tool"], approval["args"], "denied:" + err.code, None, approval_id)
            raise
        if self._same_person(approver, approval["principal"]):
            self.state.audit(approver, approval["tool"], approval["args"], "denied:self_approval", None, approval_id)
            raise Denied("self_approval", "The person who asked can't approve their own request.")
        decided = self.state.set_approval_status(
            approval_id, "pending", "approved" if approve else "rejected",
            approver=approver, note=note, decided=self.clock(),
        )
        if decided is None:
            raise Denied("already_decided", f"This request is already {approval['status']}.")
        self.state.audit(approver, approval["tool"], approval["args"], decided["status"], note, approval_id)
        return decided

    def run_approved(self, token: str | None, approval_id: str, runners: dict[str, Callable[..., str]]) -> str:
        """Run an approved request exactly once, as the person who asked for it, with the approved arguments."""
        started = time.perf_counter()
        try:
            principal = self.authenticate(token)
        except Denied as err:
            self.state.audit("unknown", "run_approved", {"approval_id": approval_id}, "denied:" + err.code, str(err))
            return _err(err.code, str(err))
        approval = self.state.get_approval(approval_id)
        if approval is None or approval["principal"] != principal.name:
            self.state.audit(principal.name, "run_approved", {"approval_id": approval_id}, "denied:not_found")
            return _err("not_found", "No request with that id for this token.")
        if approval["status"] != "approved":
            status = approval["status"]
            return _err("not_approved", f"This request can't run: its status is {status}.", status=status)
        try:
            self._authorize(principal, approval["tool"])  # scope may have been removed since the request
        except Denied as err:
            self.state.audit(principal.name, approval["tool"], approval["args"], "denied:" + err.code, str(err),
                             approval_id)
            return _err(err.code, str(err))
        if self.state.set_approval_status(approval_id, "approved", "running") is None:
            return _err("already_run", "This request already ran.")
        out = self._run(principal.name, approval["tool"], approval["args"], runners[approval["tool"]], started,
                        approval_id)
        ok = not out.startswith('{"error"')
        self.state.set_approval_status(approval_id, "running", "done" if ok else "failed",
                                       result=json.loads(out), finished=self.clock())
        return out

    def status(self, token: str | None, approval_id: str) -> str:
        try:
            principal = self.authenticate(token)
        except Denied as err:
            return _err(err.code, str(err))
        approval = self.state.get_approval(approval_id)
        if approval is None or approval["principal"] != principal.name:
            return _err("not_found", "No request with that id for this token.")
        if approval["status"] == "pending" and self._expired(approval):
            return json.dumps({"approval_id": approval_id, "status": "expired"})
        keys = ("tool", "args", "status", "approver", "note", "result")
        return json.dumps({"approval_id": approval_id, **{k: approval[k] for k in keys}}, default=str)
