import pytest

from sec_research_agent.ingest import NoFilings, ingest_company
from sec_research_agent.models import Company


class FakeSec:
    def __init__(self, filings):
        self.filings = filings

    def lookup(self, query):
        return Company(cik="0002115436", ticker="XOM", name="ExxonMobil Holdings Corp")

    def company_facts(self, cik):
        return {}

    def list_filings(self, company, forms, limit):
        return self.filings


def test_company_with_no_10k_fails_loudly_instead_of_storing_nothing():
    # Before: "XOM: 0 chunks stored", which read like success.
    with pytest.raises(NoFilings, match="CIK 2115436.*no 10-K.*reorganized"):
        ingest_company("XOM", FakeSec([]), store=None, embedder=None)
