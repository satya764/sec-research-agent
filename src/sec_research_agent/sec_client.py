"""Small client for SEC EDGAR: ticker lookup, company facts (XBRL), filing lists and documents.

SEC rules: send a User-Agent with your name and email, stay under 10 requests per second.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

import httpx

from .models import Company, FilingRef

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

DAY = 24 * 3600


class CompanyNotFound(LookupError):
    pass


_SUFFIXES = re.compile(r"\b(corporation|corp|incorporated|inc|company|co|ltd|plc)\b")


def _plain_name(name: str) -> str:
    """'Exxon Mobil Corporation', 'EXXON MOBIL CORP' and 'Exxon Mobil Corp.' all become 'exxon mobil'."""
    words = _SUFFIXES.sub(" ", re.sub(r"[^a-z0-9& ]+", " ", name.lower()))
    return " ".join(words.split()).strip(" &")


class SecClient:
    def __init__(
        self,
        user_agent: str,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        min_interval: float = 0.12,
        aliases: dict[str, str] | None = None,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError("Set SEC_USER_AGENT to 'Your Name your@email.com' (SEC requires it).")
        self._http = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
            follow_redirects=True,
            transport=transport,
        )
        self._cache_dir = cache_dir
        self._min_interval = min_interval
        self._last_request = 0.0
        # The API answers requests on parallel threads that share this client, so the spacing
        # between SEC requests is guarded by a lock. (Each API worker process has its own client.)
        self._rate_lock = threading.Lock()
        self._tickers_lock = threading.Lock()  # separate from _rate_lock, which _get takes itself
        self._tickers: dict[str, Company] | None = None
        self._aliases = {t.strip().upper(): c.strip() for t, c in (aliases or {}).items()}

    # ---- HTTP -------------------------------------------------------------

    def _get(self, url: str) -> httpx.Response:
        for attempt in range(4):
            with self._rate_lock:
                wait = self._min_interval - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()
            resp = self._http.get(url)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                backoff = 2**attempt
                log.warning("SEC returned %s for %s, retrying in %ss", resp.status_code, url, backoff)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp
        raise RuntimeError("unreachable")

    def _cache_path(self, name: str) -> Path | None:
        if self._cache_dir is None:
            return None
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        return self._cache_dir / name

    def _cached(self, name: str, max_age: float) -> str | None:
        path = self._cache_path(name)
        if path and path.exists() and time.time() - path.stat().st_mtime < max_age:
            return path.read_text()
        return None

    def _store(self, name: str, text: str) -> None:
        path = self._cache_path(name)
        if path:
            # Write to a temp file, then rename: a reader on another thread never sees half a file.
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(text)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

    def _get_json(self, url: str, cache_name: str, max_age: float = DAY) -> dict:
        text = self._cached(cache_name, max_age)
        if text is None:
            text = self._get(url).text
            self._store(cache_name, text)
        return json.loads(text)

    # ---- Companies --------------------------------------------------------

    def tickers(self) -> dict[str, Company]:
        with self._tickers_lock:  # first requests on parallel threads fetch the ticker map once
            if self._tickers is None:
                raw = self._get_json(TICKERS_URL, "company_tickers.json", max_age=7 * DAY)
                self._tickers = {
                    row["ticker"].upper(): Company(
                        cik=str(row["cik_str"]).zfill(10), ticker=row["ticker"].upper(), name=row["title"]
                    )
                    for row in raw.values()
                }
                for ticker, cik in self._aliases.items():
                    cik = cik.zfill(10)
                    try:
                        name = self.submissions(cik).get("name") or ticker
                    except httpx.HTTPError as err:  # one bad override must not break every lookup
                        log.warning("Alias %s=%s skipped: %s", ticker, cik, err)
                        continue
                    self._tickers[ticker] = Company(cik=cik, ticker=ticker, name=name)
            return self._tickers

    def lookup(self, query: str) -> Company:
        """Find a company by ticker, CIK, or name."""
        q = query.strip()
        if not q:  # an empty name would match every company
            raise CompanyNotFound("No company given")
        tickers = self.tickers()
        if q.upper() in tickers:
            return tickers[q.upper()]
        if q.isdigit():
            cik = q.zfill(10)
            for company in tickers.values():
                if company.cik == cik:
                    return company
            # Not in the ticker map: older filers drop out of it, e.g. when a company reorganizes under
            # a new holding company and the ticker moves to the new CIK. Their filings are still on EDGAR.
            try:
                sub = self.submissions(cik)
            except httpx.HTTPStatusError as err:
                raise CompanyNotFound(f"No SEC registrant with CIK {query}") from err
            ticker = (sub.get("tickers") or [f"CIK{int(cik)}"])[0].upper()
            return Company(cik=cik, ticker=ticker, name=sub.get("name") or f"CIK {int(cik)}")
        name = _plain_name(q)
        matches = [c for c in tickers.values() if _plain_name(c.name).startswith(name)]
        matches = matches or [c for c in tickers.values() if name in _plain_name(c.name)]
        if not matches:
            raise CompanyNotFound(f"No SEC registrant matches '{query}'")
        return min(matches, key=lambda c: len(c.name))

    # ---- Data -------------------------------------------------------------

    def company_facts(self, cik: str) -> dict:
        return self._get_json(FACTS_URL.format(cik=cik), f"facts_{cik}.json")

    def submissions(self, cik: str) -> dict:
        return self._get_json(SUBMISSIONS_URL.format(cik=cik), f"submissions_{cik}.json")

    def list_filings(
        self, company: Company, forms: tuple[str, ...] = ("10-K",), limit: int = 3
    ) -> list[FilingRef]:
        recent = self.submissions(company.cik)["filings"]["recent"]
        filings: list[FilingRef] = []
        for i, form in enumerate(recent["form"]):
            if form not in forms:
                continue
            report = recent["reportDate"][i]
            filings.append(
                FilingRef(
                    cik=company.cik,
                    ticker=company.ticker,
                    company=company.name,
                    form=form,
                    accession=recent["accessionNumber"][i],
                    filing_date=date.fromisoformat(recent["filingDate"][i]),
                    report_date=date.fromisoformat(report) if report else None,
                    primary_document=recent["primaryDocument"][i],
                )
            )
            if len(filings) >= limit:
                break
        return filings

    def fetch_document(self, filing: FilingRef) -> str:
        name = f"doc_{filing.accession}.html"
        text = self._cached(name, max_age=365 * DAY)
        if text is None:
            text = self._get(filing.url).text
            self._store(name, text)
        return text

    def close(self) -> None:
        self._http.close()
