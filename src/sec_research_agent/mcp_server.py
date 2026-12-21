"""Expose the agent's tools over MCP, so Claude Desktop or any MCP client can use them.

Every call goes through the gateway (mcp_gateway.py): the client's token decides which tools it may use,
calls are rate limited per token and tool, ingest_company waits for a person's approval, and every call
or refusal is written to the audit log.

Run: SEC_MCP_TOKEN=... uv run sec-agent mcp
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

from .config import get_settings
from .factory import build_agent, build_retriever, build_sec
from .mcp_gateway import Gateway, parse_limits, parse_tokens
from .state import build_state
from .tools import ToolContext

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

server = Server("sec-research-agent")
FORMS = ("10-K", "10-Q")
MAX_FILINGS = 5


def _token() -> str | None:
    # stdio: one client per server process, so the client's config sets its own token
    return os.environ.get("SEC_MCP_TOKEN")


@lru_cache
def gateway() -> Gateway:
    from .notify import notify_approval

    s = get_settings()
    return Gateway(
        build_state(s.state_backend, s.database_url),
        parse_tokens(s.mcp_tokens),
        parse_limits(s.mcp_rate_limits),
        notify=lambda approval: notify_approval(s.slack_webhook_url, approval),
        approval_hours=s.mcp_approval_hours,
    )


@lru_cache
def _context(search: bool) -> ToolContext:
    # only filing search needs the retriever (and its embedding model); numbers and math don't
    return ToolContext(sec=build_sec(), retriever=build_retriever() if search else None)


def _tool(name: str):
    return lambda **args: _context(name == "search_filings").run(name, args)


def _ask(question: str) -> str:
    result = build_agent().ask(question)
    return json.dumps(result.model_dump(exclude={"tool_calls"}), default=str)


def _check_ingest(args: dict) -> None:
    if args["form"] not in FORMS:
        raise ValueError(f"form must be one of {', '.join(FORMS)}")
    if not 1 <= args["limit"] <= MAX_FILINGS:
        raise ValueError(f"limit must be 1 to {MAX_FILINGS}")
    if not args["company"].strip():
        raise ValueError("company is required")


def _ingest(company: str, form: str, limit: int) -> str:
    from .db import ChunkStore
    from .factory import build_embedder
    from .ingest import ingest_company as ingest

    s = get_settings()
    store = ChunkStore(s.database_url, s.embedding_dim)
    store.init_schema()
    stored = ingest(company, build_sec(), store, build_embedder(s), (form,), limit)
    return json.dumps({"company": company, "form": form, "chunks_stored": stored})


def _args(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


@server.tool()
def search_filings(
    query: str,
    company: str | None = None,
    fiscal_year: int | None = None,
    section: str | None = None,
) -> str:
    """Search 10-K/10-Q narrative text (business, risk_factors, mdna). Returns cited passages.
    Needs the filings:read scope."""
    args = _args(query=query, company=company, fiscal_year=fiscal_year, section=section)
    return gateway().call(_token(), "search_filings", args, _tool("search_filings"))


@server.tool()
def get_financial_data(company: str, metric: str, fiscal_year: int | None = None) -> str:
    """Reported XBRL values (base units) for a metric such as revenue or net_income. Needs financials:read."""
    args = _args(company=company, metric=metric, fiscal_year=fiscal_year)
    return gateway().call(_token(), "get_financial_data", args, _tool("get_financial_data"))


@server.tool()
def calculator(expression: str) -> str:
    """Evaluate plain arithmetic, e.g. (120 - 100) / 100 * 100."""
    return gateway().call(_token(), "calculator", {"expression": expression}, _tool("calculator"))


@server.tool()
def ask(question: str) -> str:
    """Answer a question end to end with citations, cost and latency. Needs the ask scope."""
    return gateway().call(_token(), "ask", {"question": question}, _ask)


@server.tool()
def ingest_company(company: str, form: str = "10-K", limit: int = 3) -> str:
    """Download a company's latest filings, embed them and store them. Needs the ingest scope, and a person
    other than you must approve it first: this returns an approval_id, then call run_approved."""
    args = {"company": company, "form": form, "limit": limit}
    return gateway().call(_token(), "ingest_company", args, _ingest, validate=_check_ingest)


@server.tool()
def run_approved(approval_id: str) -> str:
    """Run a request once it has been approved. It runs once, with the arguments that were approved."""
    return gateway().run_approved(_token(), approval_id, {"ingest_company": _ingest})


@server.tool()
def approval_status(approval_id: str) -> str:
    """Where one of your approval requests stands: pending, approved, rejected, expired, done or failed."""
    return gateway().status(_token(), approval_id)


def main() -> None:
    s = get_settings()
    if not s.mcp_tokens:
        raise SystemExit("MCP_TOKENS is empty, so every call would be refused. "
                         "Make a token: uv run sec-agent mcp-token NAME --scopes filings:read,financials:read")
    if s.state_backend != "postgres":
        print("note: STATE_BACKEND=memory, so approvals made through the API or Slack can't reach this "
              "process. Use STATE_BACKEND=postgres for the approval flow.", file=sys.stderr)  # stdout is the protocol
    server.run()
