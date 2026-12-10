import pytest
from test_agent import ScriptedLLM, make_agent, tool_use

pytest.importorskip("langgraph")
from sec_research_agent.graph_agent import ask_with_graph  # noqa: E402

PARSED = {"companies": ["AAPL"], "metric": "revenue", "fiscal_years": [2023, 2024], "question_type": "trend"}
STEPS = [
    [tool_use("a", "get_financial_data", {"company": "AAPL", "metric": "revenue"})],
    [tool_use("b", "calculator", {"expression": "(391035000000 - 383285000000) / 383285000000 * 100"})],
    [tool_use("c", "final_answer", {
        "answer": "Revenue grew about 2.0% from FY2023 to FY2024.", "found": True,
        "citations": ["F1", "F2"], "value": 2.022, "unit": "percent"})],
]
QUESTION = "How much did Apple's revenue grow from 2023 to 2024?"


def test_graph_matches_plain_loop(apple_facts):
    plain_llm, graph_llm = ScriptedLLM(PARSED, STEPS), ScriptedLLM(PARSED, STEPS)
    plain = make_agent(plain_llm, apple_facts).ask(QUESTION)
    graph = ask_with_graph(make_agent(graph_llm, apple_facts), QUESTION)
    skip = {"latency_ms"}  # wall-clock time differs between runs
    assert graph.model_dump(exclude=skip) == plain.model_dump(exclude=skip)
    assert graph_llm.calls == plain_llm.calls


def test_graph_stops_at_step_limit(apple_facts):
    loop = [[tool_use(str(i), "calculator", {"expression": "1+1"})] for i in range(3)]
    loop.append([tool_use("f", "final_answer", {"answer": "Not found in filings.", "found": False, "citations": []})])
    llm = ScriptedLLM({"companies": ["AAPL"], "question_type": "lookup"}, loop)
    result = ask_with_graph(make_agent(llm, apple_facts), "What was Apple's revenue?")
    assert result.steps == 4 and result.answer == "Not found in filings."
