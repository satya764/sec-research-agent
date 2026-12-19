"""Measure what prompt caching saves: the same questions with caching off, auto and static.

    uv run python scripts/cache_bench.py --limit 15

Needs LLM_PROVIDER=anthropic. Uses the hardest golden questions (multi-step ones), since caching pays off
when the agent calls the model several times per question. Costs a few cents.
"""

from __future__ import annotations

import argparse
import json
import statistics

from sec_research_agent.config import get_settings
from sec_research_agent.factory import build_agent


def pick(path: str, limit: int) -> list[str]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if r.get("verified") and r["type"] != "unanswerable"]
    hard = [r for r in rows if "growth" in r["id"] or r["type"] == "narrative" or "-vs-" in r["id"]]
    rest = [r for r in rows if r not in hard]
    return [r["question"] for r in (hard + rest)[:limit]]


def run(questions: list[str], cache: str) -> dict:
    settings = get_settings().model_copy(update={"prompt_cache": cache})
    agent = build_agent(settings)
    totals = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0, "cost": 0.0, "steps": 0}
    latencies = []
    for i, q in enumerate(questions, 1):
        r = agent.ask(q)
        totals["input"] += r.input_tokens
        totals["cache_read"] += r.cache_read_tokens
        totals["cache_write"] += r.cache_write_tokens
        totals["output"] += r.output_tokens
        totals["cost"] += r.cost_usd
        totals["steps"] += r.steps
        latencies.append(r.latency_ms)
        print(f"  [{cache:6} {i}/{len(questions)}] {r.steps} steps ${r.cost_usd:.4f} {q[:60]}")
    totals["median_ms"] = int(statistics.median(latencies))
    return totals


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default="evals/golden.jsonl")
    p.add_argument("--limit", type=int, default=15)
    a = p.parse_args()
    if get_settings().llm_provider != "anthropic":
        raise SystemExit("Prompt caching is an Anthropic feature: set LLM_PROVIDER=anthropic.")
    qs = pick(a.golden, a.limit)
    modes = ("off", "auto", "static")
    res = {m: run(qs, cache=m) for m in modes}
    all_in = lambda t: t["input"] + t["cache_read"] + t["cache_write"]  # noqa: E731
    print(f"\n{len(qs)} questions, model {get_settings().cheap_model}\n")
    print("| | Off | Auto (whole conversation) | Static (tools + system) |\n| --- | --- | --- | --- |")
    row = lambda label, f: print(f"| {label} | " + " | ".join(f(res[m]) for m in modes) + " |")  # noqa: E731
    row("Input tokens", lambda t: f"{all_in(t):,}")
    row("Read from cache (0.1x)", lambda t: f"{t['cache_read']:,}")
    row("Written to cache (1.25x)", lambda t: f"{t['cache_write']:,}")
    row("Model calls", lambda t: str(t["steps"]))
    row("Cost", lambda t: f"${t['cost']:.4f}")
    row("Median latency", lambda t: f"{t['median_ms'] / 1000:.1f} s")
    base = res["off"]["cost"]
    if base:
        for m in ("auto", "static"):
            print(f"{m}: {(1 - res[m]['cost'] / base) * 100:.0f}% cheaper than off")

if __name__ == "__main__":
    main()
