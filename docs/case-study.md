# Case study: cited answers for a small research team

A design case study, written the way a forward deployed engineer would scope an engagement. The customer is a
target profile, not a real client. Every number below comes from this repo's evals.

## The customer

A small investment research team: a few analysts at a fund or advisory firm who read 10-Ks and 10-Qs every
earnings season and have no dedicated AI engineer.

## Their problem

- Pulling one number (revenue, a margin, year-to-date cash flow) means finding the filing, the right table and
  the right period. Growth rates and margins need a second step by hand.
- General AI chat tools answer fast but make up figures. In [FreshFin](https://satya764.github.io/freshfin/),
  small open models asked plainly put a wrong number on 69–99% of answers about new filings.
- A wrong number in a client memo costs more than a slow one, so the team rechecks everything an AI says.

## Requirements

| Requirement | How it's measured |
| --- | --- |
| Numbers come from the filing, never from model memory | Every number traces to an SEC XBRL fact |
| Every claim has a source the analyst can open | Citation correctness, judged per answer |
| Says "Not found in filings." instead of guessing | Refusal accuracy on unanswerable questions |
| Cheap enough to use all day | Cost per question |
| Fast enough to use in a conversation | p95 latency |
| Safe with client data in the question | PII redacted before any model sees it |

## What I built, and why

| Choice | Why |
| --- | --- |
| Numbers only from the SEC's XBRL data | Exact, tagged values; tables split across text chunks are unreliable |
| A calculator tool for growth and margins | Models get arithmetic wrong; tools don't |
| Hybrid search (vector + keyword) over Items 1, 1A and 7 | Narrative questions need meaning *and* exact terms like product names |
| `final_answer` as a tool with citation ids | Citations are structured, so unknown ones are flagged automatically |
| Model must act through tools every turn | It can't answer from memory |
| Guardrails before the model | PII redaction and prompt-injection checks |
| Cheap model by default, strong model kept as an option | The evals decide, not a guess |
| MCP server | The team can use it from Claude Desktop or any MCP client, not a new app |
| Human review for answers it can't back up | An answer with no sources, or a source it never retrieved, waits for an analyst to approve or reject it; the asker sees only why it's waiting; reviewers approve or reject from buttons in Slack |

## How I proved it

- **Hand-checked eval set:** 79 questions over 9 companies' 10-Ks: Apple, Microsoft, NVIDIA, JPMorgan, HCA,
  UnitedHealth, Exxon Mobil, Walmart, Coca-Cola (lookups, multi-step math, narrative, unanswerable). Claude
  Haiku: 79/79 correct, 99% citation correctness, 100% refusal accuracy, 100% retrieval recall@5. Still a
  small set, so 100% means no failures found yet.
- **Cost:** on the first 37 questions Haiku matched Sonnet at about 1/18 the cost. On all 79: $0.0007 per
  question, 3.9 s p95. Prompt caching of the tools and system prompt cut cost a further 43% (measured).
- **Quality gate:** the eval suite runs on pull requests that change the agent or the question set, and fails under 95% accuracy.
- **Load:** 124 requests/s with 0 errors on one API process (fact lookups and cached answers; model time
  not included).
- **Why tools, not prompts:** FreshFin showed that telling a model "don't know" is fine stops wrong numbers but
  also stops right ones (95–100% refusals). Only a lookup tool got correct answers. That's the design choice
  this agent is built on.

## What broke along the way

- A 4K context window made the local model loop until the step limit; fixed with a 16K context.
- Page footers and table-of-contents links leaked into search chunks; fixed with a line filter (0 left).
- The citation judge saw only the first 1,000 characters of each passage and flagged a correct answer; it now
  sees the full passage.
- Adding Exxon stored 0 chunks and printed it like success: its ticker had moved to a new holding company with
  no 10-K yet. Ingest now fails loudly, and a moved ticker can be pointed at the old filer.

## What I'd do next for this team

1. **Ask from Slack:** questions as a Slack command (approve / reject buttons are already in).
2. **Eval questions from the team itself:** their real questions, graded by exact match for numbers.
3. **"What changed" alerts** when a covered company files a new 10-Q.
4. **More companies**, starting with the team's watchlist.
