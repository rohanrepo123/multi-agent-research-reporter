# Multi-Agent Research & Report Generator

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

Optionally set `FIRECRAWL_API_KEY` for rendered websites. With `SEARCH_PROVIDER=auto`
(the default), this key also selects Firecrawl search. Set `SEARCH_PROVIDER=duckduckgo`
to use the key-free search backend explicitly. Firecrawl search and scraping may incur charges.
This sends target URLs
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
| `TEMPERATURE` | `0` | Sampling temperature; tuning does not alter model weights |
| `FACT_CHECK_PROMPT` | `baseline` | `baseline`, `evidence_first`, or exploratory `abstention_first` |
| `SEARCH_PROVIDER` | `auto` | Firecrawl when configured, otherwise DuckDuckGo |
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
thresholds, ten offline regression cases, and ten labelled synthetic research cases.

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

<!-- measured-evaluation:start -->
## Measured evaluation and tuning — 1 December 2026

Model: `gpt-4o-mini`. These are actual API predictions on ten authored synthetic
evidence packets. Gold verdicts and rationales were excluded from model requests.

| Evaluation | Examples | Accuracy | Macro-F1 | Evidence precision | Evidence recall | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original_baseline / all_10 | 10 | 70.0% | 0.576 | 91.7% | 100.0% | 2.36 |
| baseline / reserved_comparison_4 | 4 | 75.0% | 0.600 | 100.0% | 100.0% | 1.66 |
| selected / reserved_comparison_4 | 4 | 75.0% | 0.600 | 100.0% | 100.0% | 1.59 |
| exploratory_prompt / reused_all_10 | 10 | 100.0% | 1.000 | 91.7% | 100.0% | 2.51 |

### Eight-configuration development sweep

Selection used six examples only. The other four were reserved for the initial
baseline-versus-selected comparison. All ten remain a small, authored development
benchmark; they are not an independently adjudicated production evaluation.

| Prompt | Temperature | Evidence characters/source | Accuracy | Macro-F1 | Evidence precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.0 | 120 | 66.7% | 0.533 | 87.5% |
| baseline | 0.0 | 8000 | 66.7% | 0.556 | 87.5% |
| baseline | 0.2 | 120 | 66.7% | 0.533 | 87.5% |
| baseline | 0.2 | 8000 | 83.3% | 0.822 | 87.5% |
| evidence_first | 0.0 | 120 | 66.7% | 0.533 | 100.0% |
| evidence_first | 0.0 | 8000 | 66.7% | 0.556 | 87.5% |
| evidence_first | 0.2 | 120 | 66.7% | 0.533 | 87.5% |
| evidence_first | 0.2 | 8000 | 66.7% | 0.556 | 100.0% |

Development selection chose the baseline prompt, temperature 0.2, and an 8,000-character
evidence budget. On the reserved four examples it tied the original baseline at 75%
accuracy and 0.600 macro-F1. The evidence-first rewrite did not produce a reliable gain.

### Error analysis and exploratory prompt change

The original baseline misclassified all three insufficient-evidence examples as
contradicted. Its rationales treated the absence of a comparison, causal identification,
or held-out measurement as proof that the claim was false. The `abstention_first`
prompt explicitly requires affirmative opposing evidence for a contradiction.

After that revision, the reused ten examples scored 100% accuracy and 1.000 macro-F1,
versus 70% and 0.576 for the baseline. This is an **exploratory, post-error-analysis result**;
it is not a fresh holdout gain. There was one run per configuration, no seed-based
replication, and no significance or confidence-calibration claim. Latency is descriptive.

Both all-example runs had 100% valid citation IDs and 100% evidence recall; evidence
precision remained 91.7%, so correct verdicts did not eliminate extra evidence citations.
The original default is preserved. Try `FACT_CHECK_PROMPT=abstention_first` with
`TEMPERATURE=0` as an experimental setting, then validate it on newly labelled examples.

### Integration checks

- Automated tests: **48 passed** under the installed Python 3.13 Anaconda environment.
- Golden software contracts: **10/10 passed**, including five intended rejections.
- The initial live client exposed missing SOCKS support and an optional Brotli decoder
  incompatibility. Requirements now include SOCKS support, and model requests use gzip/deflate.
- DuckDuckGo returned no results for the live probe in this environment. Firecrawl search
  was added as a selectable backend; `auto` selects it when a Firecrawl key is configured.
- Live Firecrawl-backed pipeline status: **completed**. See the saved integration record.
- All five agents executed; retrieved 4 sources and checked 6 claims.
  Markdown and PDF exports succeeded in 154.3 seconds.
  This is a functional smoke test, not a factual-accuracy benchmark.
- [Example generated report](evaluation/results/configuration_comparison/live_example.md).

### Reproduce and inspect

```powershell
python -m pytest -q
python -m evaluation.run --mode contracts
python -m evaluation.run --mode live --prompt baseline --temperature 0 --evidence-chars 8000 --output evaluation/results/baseline-rerun
python -m evaluation.tune --output evaluation/results/tuning-rerun
python -m evaluation.run --mode live --prompt abstention_first --temperature 0 --evidence-chars 8000 --output evaluation/results/exploratory-rerun
```

The grid makes at most 56 model requests before retries; each all-example run adds ten.
These settings tune prompts and inference configuration, not model weights. The final
source limit and retrieval budgets are separate from this frozen-evidence experiment.

[Comparison CSV](evaluation/results/configuration_comparison/comparison.csv) ·
[Baseline predictions](evaluation/results/configuration_comparison/baseline.json) ·
[Complete grid and final comparison](evaluation/results/configuration_comparison/tuning/experiment.json) ·
[Exploratory predictions](evaluation/results/configuration_comparison/exploratory_prompt.json) ·
[Live pipeline record](evaluation/results/configuration_comparison/live_pipeline.json)

Earlier files documenting blocked runs are retained as historical records and superseded
by this dated comparison. No API keys, .env files, or private local configuration are included.
<!-- measured-evaluation:end -->
