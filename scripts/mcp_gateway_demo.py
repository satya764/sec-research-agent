"""The MCP gateway end to end, over real MCP (stdio), against your Postgres.

Two clients with different scopes, a refused call, an ingest that waits for approval, a self-approval that is
refused, an approval by someone else, one run, a second run that is refused, and the audit log of all of it.

    docker compose up -d db
    uv run sec-agent db-lockdown            # once, as the database owner; prints the app role's DATABASE_URL
    DATABASE_URL=<that url> uv run python scripts/mcp_gateway_demo.py
"""

from __future__ import annotations

import asyncio
import json
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from sec_research_agent.config import get_settings
from sec_research_agent.mcp_gateway import Gateway, hash_token, new_token, parse_approvers, parse_tokens
from sec_research_agent.state import build_state

settings = get_settings()
run = new_token()[-4:]  # fresh names each run, so the last run's calls don't count against the rate limit
ANALYST, DATA_ENG = f"analyst-{run}", f"data-eng-{run}"
analyst, data_eng = new_token(), new_token()
TOKENS = json.dumps([
    {"name": ANALYST, "sha256": hash_token(analyst), "scopes": ["filings:read", "financials:read"]},
    {"name": DATA_ENG, "sha256": hash_token(data_eng), "scopes": ["ingest"], "slack_user": "U_DATA_ENG"},
])
# satya is an approver and also owns the data-eng token: same Slack id, so he can't approve data-eng's requests
APPROVERS = "ops-lead:U_OPS_LEAD,satya:U_DATA_ENG"
ENV = {**os.environ, "MCP_TOKENS": TOKENS, "MCP_APPROVERS": APPROVERS, "STATE_BACKEND": "postgres",
       "SLACK_WEBHOOK_URL": ""}


async def as_client(token: str, steps):
    params = StdioServerParameters(command="uv", args=["run", "sec-agent", "mcp"], env={**ENV, "SEC_MCP_TOKEN": token})
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await steps(session)


async def call(session, tool: str, **args) -> dict:
    out = json.loads((await session.call_tool(tool, args)).content[0].text)
    print(f"  {tool}({', '.join(f'{k}={v!r}' for k, v in args.items())})\n    -> {json.dumps(out)[:200]}")
    return out


async def main() -> None:
    print(f"{ANALYST} (filings:read, financials:read)")

    async def analyst_steps(s):
        await call(s, "get_financial_data", company="NVDA", metric="revenue", fiscal_year=2026)
        await call(s, "ask", question="How did NVIDIA's revenue change?")  # no ask scope
        await call(s, "ingest_company", company="NVDA")  # no ingest scope

    await as_client(analyst, analyst_steps)

    print(f"\n{DATA_ENG} (ingest)")
    approval_id = (await as_client(data_eng, lambda s: call(s, "ingest_company", company="NVDA", limit=1)))["approval_id"]

    print("\nreviewers")
    gateway = Gateway(build_state("postgres", settings.database_url), parse_tokens(TOKENS), {"*": 0},
                      approvers=parse_approvers(APPROVERS))
    clicks = [  # (who, Slack user id of the click): only the id counts, display names can be changed
        ("someone in the channel", "U_RANDOM"),
        ("satya, who owns the data-eng token", "U_DATA_ENG"),
        ("ops-lead", "U_OPS_LEAD"),
    ]
    for who, slack_id in clicks:
        try:
            status = gateway.decide(approval_id, True, None, "demo", slack_user=slack_id)["status"]
            print(f"  {who} clicks Approve -> {status}")
        except Exception as err:
            print(f"  {who} clicks Approve -> refused: {err}")

    print(f"\n{DATA_ENG} runs it")

    async def run_steps(s):
        await call(s, "run_approved", approval_id=approval_id)
        await call(s, "run_approved", approval_id=approval_id)  # second time: refused

    await as_client(data_eng, run_steps)

    print("\naudit log (newest last)")
    for e in reversed(gateway.state.audit_log(8)):
        print(f"  {e['principal']:<16} {e['tool']:<18} {e['outcome']:<22} {e['approval_id'] or ''}")
    gateway.state.close()


if __name__ == "__main__":
    asyncio.run(main())
