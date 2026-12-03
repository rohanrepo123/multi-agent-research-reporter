# Multi-Agent Research & Report Generator

Current dashboard and multi-provider evaluation setup: see [EXPERIMENTS.md](EXPERIMENTS.md).

A modular Python engine that turns a research topic into a source-backed Markdown
report and optional PDF. A LangGraph supervisor coordinates research, analysis,
claim verification, and writing. The graph and CLI are independent, ready for a
future Streamlit interface or API.

This refactors the original `awesome-llm-apps` competitor intelligence example,
replacing its monolithic Streamlit/Agno implementation with a general research engine.

## Architecture

```mermaid
flowchart TD
    U[Research topic] --> S[Supervisor]
    S --> R[Researcher]
    S --> A[Analyst]
    S --> F[Fact checker]
    S --> W[Writer]
    R --> S
    A --> S
    F --> S
    W --> S
    S --> O[Markdown and optional PDF]
```

Researcher and Fact checker both call search and scraping adapters. Every agent
reads shared typed state and returns a partial update. Messages use LangGraph's
append reducer; evidence and derived artifacts are explicit snapshots. The
supervisor uses structured LLM routing when multiple choices are legal. Guards
prevent early completion; research budgets bound loops. Research invalidates
analysis and checks so new evidence cannot leave stale results.

| Component | Responsibility |
| --- | --- |
| `agents/supervisor.py` | Dynamic routing, prerequisites, finite iteration |
| `agents/researcher.py` | Query planning, tool execution, sourced findings |
| `agents/analyst.py` | Atomic claims, structure, evidence gaps |
| `agents/fact_checker.py` | Verification searches, verdicts, confidence |
| `agents/writer.py` | Report sections tied to checked claim IDs |
| `tools/search.py` | DuckDuckGo adapter using `ddgs` |
| `tools/scrape.py` | Direct HTML/text or optional Firecrawl v2 |
| `models.py`, `state.py` | Pydantic contracts and shared TypedDict state |
| `graph.py`, `llm.py` | Dependency injection, orchestration, model calls |
| `reporting.py`, `main.py` | Citation rendering, atomic exports, CLI |
| `tests/` | Offline workflow, integrity, retrieval, and export tests |

## Setup

Use Python 3.11-3.13. From this app's directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Never commit it. `OPENAI_MODEL` defaults to
`gpt-4o-mini`; use an accessible OpenAI model supporting structured JSON Schema
output. Model calls incur provider charges. DuckDuckGo needs no API key.

Optionally set `FIRECRAWL_API_KEY` for rendered websites. This sends target URLs
to Firecrawl and may incur additional charges. Without it, HTML/plain text is
retrieved directly; PDFs and JavaScript-only pages are unsupported by that adapter.
On macOS/Linux activate with `source .venv/bin/activate` and use `cp` to copy `.env`.

## Run

```powershell
python main.py "Compare RAG and fine-tuning for enterprise search"
python main.py "Recent advances in non-Cartesian MRI reconstruction" -o reports/mri.md --pdf reports/mri.pdf
python main.py
```

The last command prompts for a topic. Reports go to stdout; progress goes to stderr.
Files are saved only when paths are supplied. Existing files are protected unless
`--overwrite` is passed. `--verbose` enables additional application logging.
Exit codes: 0 success, 1 execution/provider failure, 2 invalid input/configuration
or conflicting outputs, 130 cancellation. Exports are atomic individually, not as
a multi-file transaction; PDF failure can occur after Markdown was saved.

The legacy `python competitor_agent_team.py "topic"` forwards to the CLI.
`streamlit run competitor_agent_team.py` is no longer the launch command.

### Programmatic use

```python
from config import Settings
from graph import build_graph
from state import initial_state

app = build_graph(Settings())
result = app.invoke(initial_state("Evidence-based evaluation of RAG systems"),
                    config={"recursion_limit": 40})
print(result["final_report"])
```

For UI progress use `app.stream(..., stream_mode="updates")`. `build_graph` accepts
model, search, scraper, and checkpointer dependencies. Persistent checkpoints need
a thread ID and storage backend; persistence is not enabled by default.

## Evidence and reliability

- Agent outputs use Pydantic validation and structured JSON Schema responses.
  Tool execution is programmatic from a structured search plan, rather than an
  unrestricted model tool-call loop.
- Search snippets are discovery hints only. Retrieved pages provide evidence.
  Stable source IDs derive from normalized URLs and duplicates are skipped.
- The fact checker attempts extra searches within the shared source budget. It
  must cover every claim once and cannot cite unknown evidence IDs.
- Confidence is an **uncalibrated model assessment**, not proof or probability of
  truth. Scores are capped at 0.75 for fewer than two source hostnames, 0.95 otherwise,
  and 0.49 for insufficient evidence. Different hosts do not prove independence.
- The renderer builds citations from validated claim/source relationships, flags
  unresolved claims, and includes an evidence-audit appendix. This prevents invented
  reference IDs, but cannot guarantee semantic correctness. Review the sources.
- Retryable model errors and network timeouts have bounded exponential retries.
  Per-source failures become report limitations. Authentication and integrity
  failures stop execution. No usable evidence means no report.
- Page content is untrusted data, separated from instructions in prompts. Direct
  retrieval blocks private/reserved IPs, validates redirects, limits response size,
  and checks MIME types. A public deployment additionally needs network egress
  controls against DNS rebinding, authentication, quotas, and monitoring.
- PDF export is text-first, preserves reference URLs, and never executes HTML or
  fetches remote assets. It is not a full Markdown renderer. The bundled font does
  not guarantee coverage for every script or glyph.

## Configuration and cost controls

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_MODEL` | `gpt-4o-mini` | Structured-output model |
| `MAX_RESEARCH_ROUNDS` | `2` | Research passes, range 1-4 |
| `MAX_SOURCES` | `12` | Shared source cap, range 2-24 |
| `SEARCH_RESULTS` | `3` | Results per query, range 1-5 |
| `REQUEST_TIMEOUT` | `30` | Model/scrape timeout in seconds |
| `SOURCE_CHAR_LIMIT` | `8000` | Per-source character limit |

Each research pass plans at most three searches and extracts twelve findings.
Analysis produces at most eight claims. Verification searches once per claim while
capacity remains. The initial research pass reserves half the source capacity for
verification. Caps bound context and retrieval, not exact spend: token usage and
retries affect cost. Search uses its own 20-second timeout.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

Tests use deterministic model/search/scraper doubles without API keys or external
network access. They cover complete graph execution, research loops, invalid routes,
bad citations, retrieval failures, URL restrictions, response limits, and exports.
Offline tests do not validate provider availability or model research quality.

## Golden evaluation

See [evaluation/README.md](evaluation/README.md) for the predefined metrics and
thresholds, ten offline regression cases, and eight labelled synthetic research cases.

```powershell
python -m evaluation.run --mode contracts
# Requires OPENAI_API_KEY; evaluates the real fact checker on frozen evidence:
python -m evaluation.run --mode live
```

To copy an extracted standalone project into a new D: folder, run
`./Install-On-D.ps1` locally. It refuses a nonempty destination and excludes `.env`.

## Future extensions

- Streamlit with streamed progress and source inspection.
- SQLite/Postgres checkpointers and opt-in memory with retention controls.
- Tavily, academic search, PDF ingestion, and source reliability metadata.
- Exact quotation checks, evaluation datasets, and confidence calibration.
- Async retrieval, caching, cost budgets, and structured telemetry.
- Human review before publication and richer export templates.

## Attribution

Based on [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/advanced_ai_agents/multi_agent_apps/agent_teams/ai_competitor_intelligence_agent_team).
Preserve the upstream license and attribution when redistributing this refactor.
See the included `LICENSE` when using this folder separately.
