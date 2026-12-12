from datetime import date

from sec_research_agent.models import AskResult, Citation
from sec_research_agent.review import review_reasons
from sec_research_agent.state import MemoryState

SOURCE = Citation(
    source_id="F1", kind="fact", company="AAPL", form="10-K", filing_date=date(2024, 11, 1),
    url="https://www.sec.gov/", snippet="Revenue",
)


def test_review_reasons():
    sourced = AskResult(question="q", answer="a", found=True, citations=[SOURCE])
    assert review_reasons(sourced) == []
    assert review_reasons(sourced.model_copy(update={"citations": []})) == ["answer has no sources"]
    assert review_reasons(sourced.model_copy(update={"invalid_citations": ["F9"]})) == [
        "cites sources it never retrieved: F9"
    ]
    # refusals and blocked questions are already safe, so they never wait
    assert review_reasons(AskResult(question="q", answer="Not found in filings.", found=False)) == []
    assert review_reasons(AskResult(question="q", answer="Blocked.", found=True, blocked=True)) == []


def test_memory_reviews_are_decided_once():
    s = MemoryState()
    s.put_review("r1", {"answer": "x"})
    assert [r["id"] for r in s.pending_reviews()] == ["r1"]
    decided = s.decide_review("r1", approved=False, note="wrong")
    assert decided["status"] == "rejected" and decided["note"] == "wrong"
    assert s.decide_review("r1", approved=True, note=None) is None
    assert s.decide_review("missing", approved=True, note=None) is None
    assert s.pending_reviews() == []
