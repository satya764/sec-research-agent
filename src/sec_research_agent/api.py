"""HTTP API. Run: uv run sec-agent serve  (docs at http://localhost:8000/docs)

Stateless workers: rate limits, cached answers and chat history live in the state store
(Postgres in production), so any number of API instances can run behind a load balancer.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
import uuid
from functools import lru_cache

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .agent import Agent
from .config import get_settings
from .models import AskResult, FactPoint
from .notify import notify_review
from .review import held, rejected, review_reasons
from .state import StateStore, build_state
from .tracing import setup_tracing

log = logging.getLogger("sec_research_agent.api")
settings = get_settings()
setup_tracing()
if not settings.api_key:
    log.warning("API_KEY is not set: /ask and /facts are open to anyone who can reach this server")

app = FastAPI(title="SEC Filings Research Agent", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "X-Approver-Key"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    # At least 16 random characters (the UI sends a random hex id), so one user can't guess another's id
    # and read into their conversation.
    session_id: str | None = Field(None, min_length=16, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class ReviewDecision(BaseModel):
    approve: bool
    note: str | None = Field(None, max_length=500)


class ApprovalDecision(BaseModel):
    # No "who decided" field: that comes from the caller's X-Approver-Key, so nobody can claim another name.
    approve: bool
    note: str | None = Field(None, max_length=500)


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info(json.dumps({
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "ms": round((time.perf_counter() - started) * 1000),
    }))
    return response


@lru_cache
def get_state() -> StateStore:
    return build_state(settings.state_backend, settings.database_url)


@lru_cache
def get_agent() -> Agent:
    from .factory import build_agent

    return build_agent()


@lru_cache
def get_sec():
    from .factory import build_sec

    return build_sec()


def require_key(x_api_key: str | None = Header(None)) -> None:
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header.")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResult, dependencies=[Depends(require_key)])
def ask(
    body: AskRequest,
    request: Request,
    background: BackgroundTasks,
    agent: Agent = Depends(get_agent),
    state: StateStore = Depends(get_state),
) -> AskResult:
    client = request.client.host if request.client else "unknown"
    if not state.allow(client, settings.rate_limit_per_minute):
        raise HTTPException(status_code=429, detail="Too many requests, try again in a minute.")

    history = state.history(body.session_id) if body.session_id else []
    key = " ".join(body.question.lower().split())
    if not history and (hit := state.cache_get(key, settings.answer_cache_seconds)):
        return AskResult.model_validate(hit)

    result = agent.ask(body.question, history=history)
    if settings.review_low_confidence and (reasons := review_reasons(result)):
        review_id = uuid.uuid4().hex
        state.put_review(review_id, result.model_dump(mode="json"))
        # after the response is sent, so a slow Slack never delays the asker
        background.add_task(notify_review, settings.slack_webhook_url, review_id, result, reasons)
        return held(result, review_id)
    if not history and result.found and not result.blocked:
        state.cache_put(key, result.model_dump(mode="json"))
    if body.session_id:
        state.add_turn(body.session_id, body.question, result.answer)
    return result


def _review_view(review: dict) -> AskResult:
    result = AskResult.model_validate(review["result"])
    if review["status"] == "approved":
        return result.model_copy(update={"review_id": review["id"]})
    if review["status"] == "rejected":
        return rejected(result, review["id"])
    return held(result, review["id"])


@app.get("/reviews", dependencies=[Depends(require_key)])
def pending_reviews(state: StateStore = Depends(get_state)) -> list[dict]:
    """For the reviewer: every held answer, in full, with the reasons it was held."""
    return [
        {"id": r["id"], "reasons": review_reasons(AskResult.model_validate(r["result"])), "result": r["result"]}
        for r in state.pending_reviews()
    ]


@app.get("/reviews/{review_id}", response_model=AskResult, dependencies=[Depends(require_key)])
def get_review(review_id: str, state: StateStore = Depends(get_state)) -> AskResult:
    """For the asker: the answer once approved, otherwise its status."""
    review = state.get_review(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail="Unknown review id.")
    return _review_view(review)


def _decide(state: StateStore, review_id: str, approve: bool, note: str | None) -> dict:
    """Shared by the HTTP endpoint and the Slack buttons."""
    if state.get_review(review_id) is None:
        raise HTTPException(status_code=404, detail="Unknown review id.")
    review = state.decide_review(review_id, approve, note)
    if review is None:
        raise HTTPException(status_code=409, detail="This answer was already reviewed.")
    if review["status"] == "approved":
        result = AskResult.model_validate(review["result"])
        state.cache_put(" ".join(result.question.lower().split()), review["result"])
    return review


@app.post("/reviews/{review_id}", response_model=AskResult, dependencies=[Depends(require_key)])
def decide_review(review_id: str, body: ReviewDecision, state: StateStore = Depends(get_state)) -> AskResult:
    return _review_view(_decide(state, review_id, body.approve, body.note))


def _update_slack_message(response_url: str, text: str) -> None:
    import httpx

    try:
        httpx.post(response_url, json={"replace_original": True, "text": text}, timeout=5.0).raise_for_status()
    except httpx.HTTPError as err:
        log.warning("Could not update the Slack message: %s", err)


@app.post("/slack/actions")
async def slack_actions(request: Request, background: BackgroundTasks,
                        state: StateStore = Depends(get_state)) -> dict:
    """Approve / Reject clicks from Slack. Authenticated by Slack's signature, not the API key."""
    from .slack import parse_action, verify

    body = await request.body()
    if not settings.slack_signing_secret:
        raise HTTPException(status_code=404, detail="Slack buttons are not configured.")
    if not verify(settings.slack_signing_secret, request.headers.get("x-slack-request-timestamp", ""),
                  body, request.headers.get("x-slack-signature", "")):
        raise HTTPException(status_code=401, detail="Bad Slack signature.")
    click = parse_action(body)
    if click is None:
        return {}
    # async handler (it needs the raw body for the signature), so run the DB work off the event loop
    if click.kind == "mcp":
        text = await run_in_threadpool(_decide_mcp_text, state, click.item_id, click.approve, click.user, click.user_id)
    else:
        try:
            review = await run_in_threadpool(_decide, state, click.item_id, click.approve, f"via Slack by {click.user}")
            text = f"{'Approved' if click.approve else 'Rejected'} by {click.user}: review `{click.item_id}`"
            log.info("review %s %s in Slack by %s", click.item_id, review["status"], click.user)
        except HTTPException as err:
            text = f"Review `{click.item_id}`: {err.detail}"
    if click.response_url.startswith("https://hooks.slack.com/"):  # only ever call back to Slack itself
        background.add_task(_update_slack_message, click.response_url, text)
    return {}


# ---- MCP gateway approvals (requests made by MCP clients, decided here or in Slack) -----------------

def _gateway(state: StateStore):
    from .mcp_gateway import Gateway, parse_approver_keys, parse_approvers, parse_tokens

    approvers = parse_approvers(settings.mcp_approvers)
    return Gateway(state, parse_tokens(settings.mcp_tokens), {"*": 0}, approvers=approvers,
                   approver_keys=parse_approver_keys(settings.mcp_approver_keys, approvers),
                   approval_hours=settings.mcp_approval_hours)


def _decide_mcp(state: StateStore, approval_id: str, approve: bool, note: str | None, *,
                slack_user: str | None = None, approver_key: str | None = None) -> dict:
    """Slack clicks pass the clicker's user id; HTTP calls pass the caller's approver key. Either way the
    approver's name is looked up, never taken from the request."""
    from .mcp_gateway import Denied

    gateway = _gateway(state)
    try:
        return gateway.decide(approval_id, approve, gateway.approver_for_key(approver_key), note,
                              slack_user=slack_user)
    except Denied as err:
        status = {"not_found": 404, "self_approval": 403, "not_an_approver": 403}.get(err.code, 409)
        raise HTTPException(status_code=status, detail=str(err)) from err


def _decide_mcp_text(state: StateStore, approval_id: str, approve: bool, user: str, user_id: str) -> str:
    try:
        approval = _decide_mcp(state, approval_id, approve, f"via Slack ({user})", slack_user=user_id or None)
    except HTTPException as err:
        return f"MCP request `{approval_id}`: {err.detail}"
    log.info("mcp approval %s %s in Slack by %s", approval_id, approval["status"], user)
    return f"{'Approved' if approve else 'Rejected'} by {user}: MCP request `{approval_id}` ({approval['tool']})"


@app.get("/mcp/approvals", dependencies=[Depends(require_key)])
def mcp_pending(state: StateStore = Depends(get_state)) -> list[dict]:
    """MCP tool calls waiting for someone to approve them."""
    return state.pending_approvals()


@app.post("/mcp/approvals/{approval_id}", dependencies=[Depends(require_key)])
def mcp_decide(approval_id: str, body: ApprovalDecision, state: StateStore = Depends(get_state),
               x_approver_key: str | None = Header(None)) -> dict:
    """Approve or reject an MCP request. The approver is whoever owns the X-Approver-Key sent
    (sec-agent mcp-approver-key); a missing or unknown key is refused and logged."""
    return _decide_mcp(state, approval_id, body.approve, body.note, approver_key=x_approver_key)


@app.get("/mcp/audit", dependencies=[Depends(require_key)])
def mcp_audit(limit: int = 50, state: StateStore = Depends(get_state)) -> list[dict]:
    """The newest MCP audit entries: every call, refusal, approval and run."""
    return state.audit_log(min(max(limit, 1), 500))


@app.get("/facts/{company}/{metric}", response_model=list[FactPoint], dependencies=[Depends(require_key)])
def facts(company: str, metric: str, sec=Depends(get_sec)) -> list[FactPoint]:
    from .facts import METRICS, extract_series
    from .sec_client import CompanyNotFound

    if metric not in METRICS:
        raise HTTPException(status_code=404, detail=f"Unknown metric. Known: {', '.join(METRICS)}")
    try:
        co = sec.lookup(company)
    except CompanyNotFound as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    try:
        facts = sec.company_facts(co.cik)
    except Exception as err:
        log.warning("SEC company facts failed for %s: %s", co.ticker, err)
        raise HTTPException(status_code=502, detail="SEC EDGAR did not respond; try again shortly.") from err
    return extract_series(facts, metric)
