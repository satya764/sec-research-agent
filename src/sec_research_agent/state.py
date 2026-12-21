"""Shared API state: rate limits, answer cache, chat history, answers waiting for review,
and the MCP gateway's approval requests and audit log.

memory   = one process only (tests, local dev)
postgres = shared by every API instance, so the API can scale horizontally
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from threading import Lock
from typing import Protocol

POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_rate (
    client TEXT NOT NULL,
    ts DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS api_rate_client_ts ON api_rate (client, ts);
CREATE TABLE IF NOT EXISTS api_cache (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    created DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS api_turns (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS api_turns_session ON api_turns (session_id, id);
CREATE TABLE IF NOT EXISTS api_reviews (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    result JSONB NOT NULL,
    note TEXT,
    created DOUBLE PRECISION NOT NULL,
    decided DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS api_reviews_status ON api_reviews (status, created);
CREATE TABLE IF NOT EXISTS mcp_approvals (
    id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    tool TEXT NOT NULL,
    args JSONB NOT NULL,
    status TEXT NOT NULL,
    approver TEXT,
    note TEXT,
    result JSONB,
    created DOUBLE PRECISION NOT NULL,
    decided DOUBLE PRECISION,
    finished DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS mcp_approvals_status ON mcp_approvals (status, created);
CREATE TABLE IF NOT EXISTS mcp_audit (
    id BIGSERIAL PRIMARY KEY,
    ts DOUBLE PRECISION NOT NULL,
    principal TEXT NOT NULL,
    tool TEXT NOT NULL,
    args JSONB NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT,
    approval_id TEXT,
    ms INTEGER
);
CREATE INDEX IF NOT EXISTS mcp_audit_ts ON mcp_audit (ts);
-- The audit log is append-only: Postgres itself refuses to change or delete a row.
CREATE OR REPLACE FUNCTION mcp_audit_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'mcp_audit is append-only';
END $$;
CREATE OR REPLACE TRIGGER mcp_audit_no_update_delete BEFORE UPDATE OR DELETE ON mcp_audit
    FOR EACH ROW EXECUTE FUNCTION mcp_audit_append_only();
CREATE OR REPLACE TRIGGER mcp_audit_no_truncate BEFORE TRUNCATE ON mcp_audit
    FOR EACH STATEMENT EXECUTE FUNCTION mcp_audit_append_only();
"""
STATE_TABLES = ("api_rate", "api_cache", "api_turns", "api_reviews", "mcp_approvals", "mcp_audit")
log = logging.getLogger("sec_research_agent.state")
REVIEW_FIELDS = ("id", "status", "result", "note", "created", "decided")
APPROVAL_FIELDS = ("id", "principal", "tool", "args", "status", "approver", "note", "result", "created", "decided",
                   "finished")
AUDIT_FIELDS = ("id", "ts", "principal", "tool", "args", "outcome", "detail", "approval_id", "ms")


class StateStore(Protocol):
    def allow(self, client: str, per_minute: int) -> bool: ...
    def cache_get(self, key: str, max_age: float) -> dict | None: ...
    def cache_put(self, key: str, value: dict) -> None: ...
    def history(self, session_id: str, limit: int = 5) -> list[tuple[str, str]]: ...
    def add_turn(self, session_id: str, question: str, answer: str) -> None: ...
    def put_review(self, review_id: str, result: dict) -> None: ...
    def get_review(self, review_id: str) -> dict | None: ...
    def pending_reviews(self, limit: int = 50) -> list[dict]: ...
    def decide_review(self, review_id: str, approved: bool, note: str | None) -> dict | None: ...
    def put_approval(self, approval_id: str, principal: str, tool: str, args: dict, created: float) -> dict: ...
    def get_approval(self, approval_id: str) -> dict | None: ...
    def pending_approvals(self, limit: int = 50) -> list[dict]: ...
    def set_approval_status(self, approval_id: str, from_status: str, to_status: str, **fields) -> dict | None: ...
    def audit(self, principal: str, tool: str, args: dict, outcome: str, detail: str | None = None,
              approval_id: str | None = None, ms: int | None = None) -> None: ...
    def audit_log(self, limit: int = 50) -> list[dict]: ...


class MemoryState:
    def __init__(self, max_cache: int = 500):
        self._lock = Lock()
        self._hits: dict[str, deque[float]] = {}
        self._cache: dict[str, tuple[float, dict]] = {}
        self._turns: dict[str, deque[tuple[str, str]]] = {}
        self._reviews: dict[str, dict] = {}
        self._approvals: dict[str, dict] = {}
        self._audit: list[dict] = []
        self._max_cache = max_cache

    def allow(self, client: str, per_minute: int) -> bool:
        now = time.time()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= per_minute:
                return False
            hits.append(now)
            return True

    def cache_get(self, key: str, max_age: float) -> dict | None:
        with self._lock:
            item = self._cache.get(key)
            if item and time.time() - item[0] < max_age:
                return item[1]
            self._cache.pop(key, None)
            return None

    def cache_put(self, key: str, value: dict) -> None:
        with self._lock:
            if len(self._cache) >= self._max_cache:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (time.time(), value)

    def history(self, session_id: str, limit: int = 5) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._turns.get(session_id, []))[-limit:]

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            self._turns.setdefault(session_id, deque(maxlen=20)).append((question, answer))

    def put_review(self, review_id: str, result: dict) -> None:
        with self._lock:
            self._reviews[review_id] = dict(zip(REVIEW_FIELDS, (review_id, "pending", result, None, time.time(), None), strict=True))

    def get_review(self, review_id: str) -> dict | None:
        with self._lock:
            review = self._reviews.get(review_id)
            return dict(review) if review else None

    def pending_reviews(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._reviews.values() if r["status"] == "pending"][:limit]

    def decide_review(self, review_id: str, approved: bool, note: str | None) -> dict | None:
        """Approve or reject a pending review. None if it doesn't exist or was already decided."""
        with self._lock:
            review = self._reviews.get(review_id)
            if review is None or review["status"] != "pending":
                return None
            review.update(status="approved" if approved else "rejected", note=note, decided=time.time())
            return dict(review)

    def put_approval(self, approval_id: str, principal: str, tool: str, args: dict, created: float) -> dict:
        row = dict.fromkeys(APPROVAL_FIELDS)
        row.update(id=approval_id, principal=principal, tool=tool, args=dict(args), status="pending", created=created)
        with self._lock:
            self._approvals[approval_id] = row
            return dict(row)

    def get_approval(self, approval_id: str) -> dict | None:
        with self._lock:
            row = self._approvals.get(approval_id)
            return dict(row) if row else None

    def pending_approvals(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._approvals.values() if r["status"] == "pending"][:limit]

    def set_approval_status(self, approval_id: str, from_status: str, to_status: str, **fields) -> dict | None:
        """Move a request from one status to the next, only if it is still in from_status.
        That check-and-set is what stops a request from being approved twice or run twice."""
        with self._lock:
            row = self._approvals.get(approval_id)
            if row is None or row["status"] != from_status:
                return None
            row.update(status=to_status, **fields)
            return dict(row)

    def audit(self, principal: str, tool: str, args: dict, outcome: str, detail: str | None = None,
              approval_id: str | None = None, ms: int | None = None) -> None:
        with self._lock:
            entry = (len(self._audit) + 1, time.time(), principal, tool, dict(args), outcome, detail, approval_id, ms)
            self._audit.append(dict(zip(AUDIT_FIELDS, entry, strict=True)))

    def audit_log(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [dict(e) for e in self._audit[-limit:]][::-1]


class PostgresState:
    def __init__(self, url: str, max_size: int = 5):
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(url, min_size=1, max_size=max_size, kwargs={"autocommit": True}, open=True)
        with self._pool.connection() as conn:
            missing = [t for t in STATE_TABLES if conn.execute("SELECT to_regclass(%s)", (t,)).fetchone()[0] is None]
            if missing:  # first run on a dev database. Locked-down setups create these with `sec-agent db-lockdown`
                conn.execute(POSTGRES_SCHEMA)
            (owner,) = conn.execute(
                "SELECT pg_has_role(current_user, tableowner, 'USAGE') OR (SELECT rolsuper FROM pg_roles "
                "WHERE rolname = current_user) FROM pg_tables WHERE tablename = 'mcp_audit'"
            ).fetchone()
        if owner:
            log.warning("This database user owns mcp_audit (or is a superuser), so it could drop the append-only "
                        "trigger. For a locked audit log, run `sec-agent db-lockdown` and connect as the app role.")

    def close(self) -> None:
        self._pool.close()

    def allow(self, client: str, per_minute: int) -> bool:
        now = time.time()
        with self._pool.connection() as conn, conn.transaction():
            # serialize per client so two instances can't both let request N+1 through
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (client,))
            conn.execute("DELETE FROM api_rate WHERE client = %s AND ts < %s", (client, now - 60))
            (count,) = conn.execute("SELECT count(*) FROM api_rate WHERE client = %s", (client,)).fetchone()
            if count >= per_minute:
                return False
            conn.execute("INSERT INTO api_rate (client, ts) VALUES (%s, %s)", (client, now))
            return True

    def cache_get(self, key: str, max_age: float) -> dict | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT value FROM api_cache WHERE key = %s AND created > %s", (key, time.time() - max_age)
            ).fetchone()
        return row[0] if row else None

    def cache_put(self, key: str, value: dict) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO api_cache (key, value, created) VALUES (%s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, created = EXCLUDED.created",
                (key, json.dumps(value, default=str), time.time()),
            )

    def history(self, session_id: str, limit: int = 5) -> list[tuple[str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT question, answer FROM api_turns WHERE session_id = %s ORDER BY id DESC LIMIT %s",
                (session_id, limit),
            ).fetchall()
        return [(q, a) for q, a in reversed(rows)]

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO api_turns (session_id, question, answer, created) VALUES (%s, %s, %s, %s)",
                (session_id, question, answer, time.time()),
            )

    def put_review(self, review_id: str, result: dict) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO api_reviews (id, status, result, created) VALUES (%s, 'pending', %s, %s)",
                (review_id, json.dumps(result, default=str), time.time()),
            )

    def get_review(self, review_id: str) -> dict | None:
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT {', '.join(REVIEW_FIELDS)} FROM api_reviews WHERE id = %s", (review_id,)).fetchone()
        return dict(zip(REVIEW_FIELDS, row, strict=True)) if row else None

    def pending_reviews(self, limit: int = 50) -> list[dict]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(REVIEW_FIELDS)} FROM api_reviews WHERE status = 'pending' ORDER BY created LIMIT %s",
                (limit,),
            ).fetchall()
        return [dict(zip(REVIEW_FIELDS, row, strict=True)) for row in rows]

    def decide_review(self, review_id: str, approved: bool, note: str | None) -> dict | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"UPDATE api_reviews SET status = %s, note = %s, decided = %s WHERE id = %s AND status = 'pending' "
                f"RETURNING {', '.join(REVIEW_FIELDS)}",
                ("approved" if approved else "rejected", note, time.time(), review_id),
            ).fetchone()
        return dict(zip(REVIEW_FIELDS, row, strict=True)) if row else None

    def put_approval(self, approval_id: str, principal: str, tool: str, args: dict, created: float) -> dict:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"INSERT INTO mcp_approvals (id, principal, tool, args, status, created) "
                f"VALUES (%s, %s, %s, %s, 'pending', %s) RETURNING {', '.join(APPROVAL_FIELDS)}",
                (approval_id, principal, tool, json.dumps(args, default=str), created),
            ).fetchone()
        return dict(zip(APPROVAL_FIELDS, row, strict=True))

    def get_approval(self, approval_id: str) -> dict | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"SELECT {', '.join(APPROVAL_FIELDS)} FROM mcp_approvals WHERE id = %s", (approval_id,)
            ).fetchone()
        return dict(zip(APPROVAL_FIELDS, row, strict=True)) if row else None

    def pending_approvals(self, limit: int = 50) -> list[dict]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(APPROVAL_FIELDS)} FROM mcp_approvals WHERE status = 'pending' "
                f"ORDER BY created LIMIT %s", (limit,),
            ).fetchall()
        return [dict(zip(APPROVAL_FIELDS, r, strict=True)) for r in rows]

    def set_approval_status(self, approval_id: str, from_status: str, to_status: str, **fields) -> dict | None:
        allowed = {"approver", "note", "result", "decided", "finished"}
        if not set(fields) <= allowed:
            raise ValueError(f"unknown approval fields: {set(fields) - allowed}")
        sets = ", ".join(["status = %s"] + [f"{k} = %s" for k in fields])
        values = [to_status] + [json.dumps(v, default=str) if k == "result" else v for k, v in fields.items()]
        with self._pool.connection() as conn:
            row = conn.execute(
                f"UPDATE mcp_approvals SET {sets} WHERE id = %s AND status = %s "
                f"RETURNING {', '.join(APPROVAL_FIELDS)}",
                (*values, approval_id, from_status),
            ).fetchone()
        return dict(zip(APPROVAL_FIELDS, row, strict=True)) if row else None

    def audit(self, principal: str, tool: str, args: dict, outcome: str, detail: str | None = None,
              approval_id: str | None = None, ms: int | None = None) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO mcp_audit (ts, principal, tool, args, outcome, detail, approval_id, ms) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (time.time(), principal, tool, json.dumps(args, default=str), outcome, detail, approval_id, ms),
            )

    def audit_log(self, limit: int = 50) -> list[dict]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(AUDIT_FIELDS)} FROM mcp_audit ORDER BY id DESC LIMIT %s", (limit,)
            ).fetchall()
        return [dict(zip(AUDIT_FIELDS, r, strict=True)) for r in rows]


def lock_down(admin_url: str, role: str, password: str) -> None:
    """Make a role for the app that can append to the audit log but never change it.

    Run with an admin (owner) connection. The app then connects as `role`: it can read and write its working
    tables, but on mcp_audit it can only INSERT and SELECT, and since it owns nothing it can't drop the trigger.
    """
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(POSTGRES_SCHEMA)
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
        verb = "ALTER" if exists else "CREATE"
        conn.execute(sql.SQL(verb + " ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
            sql.Identifier(role), sql.Literal(password)))
        (db,) = conn.execute("SELECT current_database()").fetchone()
        r = sql.Identifier(role)
        for stmt in (
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), r),
            sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(r),
            sql.SQL("REVOKE CREATE ON SCHEMA public FROM {}").format(r),
            sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}").format(r),
            sql.SQL("REVOKE UPDATE, DELETE, TRUNCATE ON mcp_audit FROM {}").format(r),
            sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(r),
        ):
            conn.execute(stmt)


def build_state(backend: str, database_url: str) -> StateStore:
    if backend == "postgres":
        return PostgresState(database_url)
    if backend == "memory":
        return MemoryState()
    raise ValueError("STATE_BACKEND must be 'memory' or 'postgres'")
