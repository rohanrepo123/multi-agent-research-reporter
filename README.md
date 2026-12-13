# Multi-Agent Research & Report Generator

**Live app: [Research Atlas](https://research-atlas-live.onrender.com)**

Ask a research question, follow live agent and tool activity, inspect sources, and
download the report as Markdown or PDF. Benchmark experiments remain separate
from the deployed research app. The free Render service may take a moment to wake
up; download reports you want to keep because its storage is temporary.

Current dashboard and multi-provider evaluation setup: see [EXPERIMENTS.md](EXPERIMENTS.md).

## Research achievements

This repository now includes a repeatable, resumable comparison of retrieval
strategies and four chat providers over the same eight synthetic, labeled claim
verification cases. The evaluation runner keeps failed calls in the denominator,
stores per-case records, fingerprints the code/data/configuration, and can resume
without discarding completed rows. See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md),
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), and the saved JSON under
[`evaluation/results/experiments`](evaluation/results/experiments/).

### Findings so far

| Comparison | Result | Interpretation |
| --- | --- | --- |
| Chat model baseline, TF-IDF, eight cases | Nemotron 3 Ultra 8/8 (1.000 accuracy, 1.000 macro-F1); GPT-4o mini 7/8 (0.875, 0.886); Nemotron 3.5 Lightning 6/8; Groq GPT-OSS 7/8 | Model ranking is descriptive only; failures count as wrong. The suite is small and authored. |
| GPT-4o mini with retrieval variants | TF-IDF 7/8; OpenAI dense 6/8; parent-child 6/8; OpenAI hybrid 8/8 (1.000 macro-F1) | Hybrid improved verdict scores in this run, while citation precision fell from 0.938 to 0.792. Repeat before selecting a winner. |
| Retrieval-only ranking | Every strategy reached recall@3 1.000; parent-child and OpenAI dense/hybrid reached MRR 0.938 and nDCG@3 0.954 | Recall was saturated on the ten-document fixture. Ranking metrics distinguish strategies more than recall here. |
| BGE CUDA dense/hybrid, eight cases | Both reached recall@3 1.000, precision@3 0.375, MRR 0.875, and nDCG@3 0.908; mean query latency was 0.139 s dense and 0.020 s hybrid; p95 was 0.658 s and 0.026 s | GPU embeddings work on the RTX 4050. On this fixture BGE did not improve ranking quality over the lexical baseline. The eight-query p95 is exploratory. |
| Edge cases | G10 exposed a TF-IDF misclassification; G11 stresses weighted cohort aggregation and is missed by dense and parent-child retrieval | Edge cases reveal behavior hidden by the simple cases, but eight examples cannot establish generalization. |

The BGE measurements are from the local RTX 4050 run in
[`stage5_bge_cuda_retrieval.json`](evaluation/results/experiments/stage5_bge_cuda_retrieval.json).
An additional offline run using the existing complete BGE embedding and reranker
caches is recorded in [`bge_cuda_validation.json`](evaluation/results/bge_cuda_validation.json).
Dense and hybrid retrieval reproduced their earlier ranking metrics. The
reranker executed, but ranked this fixture poorly (recall@3 0.125, MRR 0.0625,
nDCG@3 0.0867), so it should not be treated as an improvement.

### Verification

The latest GitHub Actions matrix passed on Python 3.11 and 3.13: scoped Ruff,
85 tests on each version, and evaluation contracts (1.000 pass rate). Project
test coverage was 67%. The lint check covers the application and retrieval
modules updated for this increment; legacy evaluation files still contain
pre-existing lint findings.

### Evaluation metrics

The benchmark reports all-case verdict accuracy (provider failures count as wrong),
completed-only accuracy, macro-F1 and the three-class confusion matrix, completion
rate, error counts, and a 95% Wilson interval for accuracy. Retrieval reports
recall@k, precision@k, MRR, nDCG, and query latency. Generation reports mean,
median, and p95 latency, time to first response event and visible content,
output-token throughput, and token counts when the provider returns usage. It
also reports combined retrieval-plus-generation latency, citation precision and
recall, optional faithfulness/relevancy/contextual-recall judge scores, and deltas
from the TF-IDF baseline. Undefined metrics remain null; p95 values from eight
cases are exploratory tail estimates, not stable service-level guarantees.

### GPU retrieval and API resilience

`Setup-Evaluation.ps1 -Full` installs CUDA-enabled PyTorch on Windows before the
optional sentence-transformers stack. Local BGE embedding and cross-encoder
reranking choose CUDA automatically when available; `SENTENCE_TRANSFORMERS_DEVICE`
can be set to `auto`, `cuda`, or `cpu`. The preflight reports GPU availability
and refuses a full-feature setup when CUDA is requested but not visible. The
evaluation summary records the selected device and cold index setup time.

OpenRouter accepts the primary and backup key names, numbered keys such as
`OPENROUTER_API_KEY_1`, `OPENROUTER_API_KEY_2`, and a comma-separated
`OPENROUTER_API_KEYS` value. Requests rotate to another configured account after
authentication, credit, quota, rate-limit, or network errors. Daily quota marks
only that key unavailable for the running process; credentials are never written
to result files or failure messages. Keep all keys in a local `.env` or secret
environment variables, never in Git.

### Research workspace and retrieval reliability

The local dashboard offers quick, standard, and deep runs (1, 2, or up to 4
research rounds), source budgets, and Markdown/PDF download preferences. Saved
runs include their configuration, elapsed and per-stage timings, source domains,
and search/scrape measurements. SQLite graph checkpoints support resuming
interrupted runs, and active runs can be cancelled between graph steps. Provider
cost is reported as unavailable unless verified model pricing is configured.
Search and page-content caches are bounded and process-local, with 5- and 15-minute defaults; set
`SEARCH_CACHE_TTL_SECONDS=0` or `SCRAPE_CACHE_TTL_SECONDS=0` to disable them.
Transient search timeouts and server/rate-limit responses retry up to three
times; authentication and other permanent errors remain visible.

## Measured experiment findings (December 3, 2026)

### Follow-up CUDA cache validation (December 4, 2026)

The cached `BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base` snapshots both
load locally on the RTX 4050. The offline resolver now follows Hugging Face's
`refs/main` entry under `HF_HOME`, avoiding network access when a complete
snapshot is already present. Dense and hybrid retrieval each reached 1.000
recall@3, 0.375 precision@3, 0.875 MRR, and 0.9077 nDCG@3 across the eight
cases. The reranker reduced these to 0.125 recall@3, 0.0833 precision@3, 0.0625
MRR, and 0.0867 nDCG@3. It runs, but this result is a regression and needs
follow-up before reranking can be recommended. The small sample and cold-start
effects make latency percentiles exploratory. Run details are in
[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

The initial comparison used the same eight frozen, synthetic cases and TF-IDF
contexts across all four configured chat models. Failures count as incorrect in
all-case verdict accuracy; completion is reported separately. These small,
authored fixtures show development behavior only, not production-quality evidence.

| Chat model | Completed | Accuracy (all 8) | Macro-F1 | Mean generation latency |
| --- | ---: | ---: | ---: | ---: |
| OpenRouter Nemotron 3 Ultra | 8/8 | 1.000 | 1.000 | 11.43 s |
| OpenAI GPT-4o mini | 8/8 | 0.875 | 0.886 | 3.87 s |
| OpenRouter Nemotron 3.5 Lightning | 6/8 | 0.750 | 0.822 | 19.08 s* |
| Groq GPT-OSS 120B | 7/8 | 0.750 | 0.775 | 4.29 s* |

*Latency averages completed generations only; the two incomplete models had
connection/timeout failures. Their missing cases still count against accuracy.

On GPT-4o mini, the OpenAI embedding + lexical RRF hybrid reached 8/8 accuracy
and 1.000 macro-F1, compared with 7/8 and 0.886 for its TF-IDF baseline. Its
citation precision was 0.792 versus 0.938 for TF-IDF, so the gain came with more
citations outside the gold set. Parent-child retrieval scored 6/8 (0.730
macro-F1). Dense and hybrid retrieval each reached 1.000 recall@3 and 0.375
precision@3; on this tiny corpus these retrieval precision values did not improve.
Across the fixed Ultra run, TF-IDF, hybrid RRF, and MMR each scored 8/8, so the
lexical retrieval changes did not improve verdict accuracy there.

The edge-case comparison found a specific GPT-4o mini difference: TF-IDF
misclassified G10 (training accuracy without a held-out set) as contradicted,
while OpenAI hybrid returned insufficient, the gold label. Dense and
parent-child retrieval missed G11's weighted cohort conclusion. Even so, the
eight-case set remains too small and its ten-document corpus too limited to
reliably separate model quality; the 8/8 results are a reason to expand the
blind evaluation set, not to claim the system is solved.

The retrieval-only comparison found 1.000 recall@3 for every tested strategy.
Parent-child and OpenAI dense/hybrid retrieval raised MRR/nDCG from TF-IDF's
0.917/0.938 to 0.938/0.954, but precision@3 remained 0.375. OpenAI embedding
index creation took about 110 seconds on the first request; warm query retrieval
averaged under one second. These are descriptive results on eight cases. Local BGE embeddings were later
measured on CUDA; the cross-encoder reranker remains blocked by a Hugging Face
TLS certificate-chain failure, so no reranker score is claimed.

See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for the protocol and
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for run-level errors, artifacts, and limits.

A modular Python application that turns a research topic into a source-backed
Markdown report and optional PDF. A LangGraph supervisor coordinates research,
analysis, claim verification, and writing. A local FastAPI research workspace
provides model and search selection, saved run history, source inspection, and
report downloads; the CLI remains available for scripted runs.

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
| `tools/search.py` | Tavily and Firecrawl search adapters with reciprocal-rank fusion |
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
output. Model calls incur provider charges. Set `TAVILY_API_KEY` and/or
`FIRECRAWL_API_KEY` for web search; hybrid search combines whichever are present.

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

See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for the controlled model and
retrieval experiment sequence, and [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for
measured outcomes, incomplete stages, and limitations.

To copy an extracted standalone project into a new D: folder, run
`./Install-On-D.ps1` locally. It refuses a nonempty destination and excludes `.env`.

## Future extensions

- Streamlit with streamed progress and source inspection.
- SQLite/Postgres checkpointers and opt-in memory with retention controls.
- Academic search, PDF ingestion, and source reliability metadata.
- Exact quotation checks, evaluation datasets, and confidence calibration.
- Async retrieval, caching, cost budgets, and structured telemetry.
- Human review before publication and richer export templates.

## Attribution

Based on [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/advanced_ai_agents/multi_agent_apps/agent_teams/ai_competitor_intelligence_agent_team).
Preserve the upstream license and attribution when redistributing this refactor.
See the included `LICENSE` when using this folder separately.
