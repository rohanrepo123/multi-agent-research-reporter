# Experiment log

## Reusing the local BGE cache on CUDA (December 4, 2026)

The existing Hugging Face cache already contains complete snapshots of both
`BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base`. Direct loading confirmed
the embedding model produces finite 384-dimensional vectors on the RTX 4050.
The benchmark had failed earlier because its offline model lookup used the
repository name instead of resolving the cache's `refs/main` snapshot. The
retriever now resolves complete cached snapshots from `HF_HOME`; optional
`BGE_MODEL_PATH` and `BGE_RERANKER_PATH` variables can select explicit local
snapshots. No model was copied or downloaded.

An eight-case, retrieval-only run completed for BGE dense, hybrid, and rerank
on CUDA (24/24 rows, no retrieval errors). Dense and hybrid each scored
recall@3 1.000, precision@3 0.375, MRR 0.875, and nDCG@3 0.9077. Their mean
retrieval times were 0.1348 s and 0.0111 s; p95 was 0.6430 s and 0.0148 s.
Reranking scored recall@3 0.125, precision@3 0.0833, MRR 0.0625, and nDCG@3
0.0867; mean retrieval was 0.2937 s and p95 1.3377 s. The reranker therefore
ran successfully but degraded retrieval badly on this fixture. Its predictions
also saturated near 1.0 after sigmoid activation; inspect calibration and model
compatibility before using this reranker. These metrics include cold-start and
first-query overhead and are exploratory on eight examples.

The focused cache-resolution tests passed (2/2). A project test run excluding
the dashboard HTTP test module passed (76/76). The full run hung at
`tests/test_dashboard.py::test_api_has_no_evaluation_write` inside the API
TestClient in this Windows Python 3.13 environment; it was stopped, so this
local run does not establish a full-suite pass. Pytest also emitted the existing
`pytest-asyncio` default-loop-scope deprecation warning.

## GPU setup and expanded metrics (December 3, 2026)

The Windows full-evaluation installer now pins CUDA-enabled PyTorch 2.14.1 and
torchvision 0.29.1 from the official CUDA 13.0 wheel index before installing
sentence-transformers. It also includes PyPI as a secondary index so PyTorch's
non-CUDA dependencies install. The full environment passed preflight on the
NVIDIA RTX 4050 Laptop GPU (CUDA runtime 13.0).

The eight-case local BGE dense/hybrid retrieval run completed on CUDA. Both
strategies reached recall@3 1.000, precision@3 0.375, MRR 0.875, and nDCG@3
0.9077. Dense averaged 0.1385 seconds per query (p95 0.6584 seconds); hybrid
averaged 0.0198 seconds (p95 0.0257 seconds). The first dense run included
model/index initialization; the saved rerun used a cached index, and query p95
still includes first-query warmup. Both strategies matched rather than improved
on the lexical ranking metrics in this small ten-document corpus.

The cross-encoder reranker did not complete. Its model snapshot is partial, and
the runtime failed to fetch missing Hugging Face metadata with
`CERTIFICATE_VERIFY_FAILED` (self-signed certificate chain). TLS verification
was kept enabled. This is an environment/network blocker; no reranker quality or
latency result is claimed. BGE embedding GPU inference is verified.

The provider benchmark now includes median and p95 generation latency, p95
retrieval and combined latency, output-token mean/p95, Wilson 95% accuracy
intervals, citation precision aggregated across examples, and categorized
failures alongside the existing accuracy, macro-F1, confusion matrix, retrieval
ranking, and optional judge metrics. Historical stage summaries were recomputed
from their saved case rows; no provider calls were rerun. With only eight examples,
p95 and interval estimates should be treated as exploratory. Retrieval-only
summaries report retrieval success and ranking metrics without inventing verdict
accuracy or F1.

OpenRouter failover now rotates through the primary, backup, numbered, and
comma-separated keys. Daily quota exhausts only the affected key. The direct
client and dashboard's streaming gateway both continue with another account for
provider/network failures, and record only the key slot, never the secret.

The protocol is defined in `EXPERIMENT_PLAN.md`. All comparisons use the eight
authored synthetic cases G05-G13 at k=3. Raw result files are under
`evaluation/results/experiments/`; they contain per-case predictions, retrieval
contexts, metrics, and failure classes, but no credentials.

## Stage 0 — Repairs and readiness

- Removed DuckDuckGo from runtime search selection, settings, dependencies, UI,
  and current documentation. Tavily and Firecrawl are selectable individually
  or through hybrid reciprocal-rank fusion.
- Structured model outputs now retry up to three times with sanitized schema
  feedback. If findings extraction still fails, acquired sources and warnings
  are returned to graph state and saved in the dashboard run record.
- Repaired stale tests for the Firecrawl adapter, eight-case 4/4 split, and
  environment-independent evaluation preflight. Added regression tests for
  structured retry and evidence preservation.
- Full offline suite: **69 passed** with normal pytest startup. Ten offline contract cases:
  **10/10 passed** (1.000 valid acceptance and invalid rejection).
- Provider preflight passed for all four chat models and OpenAI embeddings.
  Local BGE/reranker preflight failed because `torch` and
  `sentence_transformers` are absent. An isolated full-feature install was
  attempted, then stopped because package downloads were extremely slow; no
  local reranker result is claimed.
- `compileall` passed. Ruff is absent from the available runtime, so lint was not
  run. The browser automation check requires Playwright/Edge and was not run.

## Stage 1 — Retrieval only

`stage1_lexical_matrix.json` compares TF-IDF, word/character RRF, MMR, and
parent-child retrieval. Each had 1.000 recall@3 and 0.375 precision@3. MRR/nDCG:

| Strategy | MRR | nDCG@3 | Mean retrieval time |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.9167 | 0.9375 | 0.0012 s |
| Hybrid RRF | 0.8750 | 0.9077 | 0.0018 s |
| MMR | 0.9167 | 0.9375 | 0.0012 s |
| Parent-child | 0.9375 | 0.9539 | 0.0015 s |

`stage1_openai_retrieval.json` shows OpenAI dense and dense+lexical hybrid both
at 1.000 recall@3, 0.375 precision@3, 0.9375 MRR, and 0.9539 nDCG@3. Cold
embedding-index setup took about 109.8 seconds. The reported dense mean retrieval
time includes that cold setup; subsequent query retrieval was below one second.

## Stage 2 — Chat-model baseline with TF-IDF

`stage2_baseline_model_tfidf.json` compares all four configured models on the
same cases. Three of 32 generation requests failed; they remain in the eight-case
denominator. Summary accuracy counts each missing prediction as wrong.
The separate one-case smoke file confirms the Lightning connection failure was
intermittent rather than a stable model-quality outcome.

| Model | Completed | All-case accuracy | Macro-F1 | Mean latency* |
| --- | ---: | ---: | ---: | ---: |
| Nemotron 3 Ultra | 8/8 | 1.000 | 1.000 | 11.43 s |
| GPT-4o mini | 8/8 | 0.875 | 0.8857 | 3.87 s |
| Nemotron 3.5 Lightning | 6/8 | 0.750 | 0.8222 | 19.08 s |
| GPT-OSS 120B (Groq) | 7/8 | 0.750 | 0.7746 | 4.29 s |

*Mean latency uses completed generations only. Lightning had two
`OpenAIConnectionError` failures; GPT-OSS had one `APITimeoutError`.

Nemotron 3 Ultra and GPT-4o mini each cited all gold evidence on completed rows.
Do not interpret 8/8 as a broad accuracy claim: this is a tiny authored suite.

## Stage 3 — Retrieval impact with fixed models

`stage3_retrieval_ablation_ultra.json` completed TF-IDF, hybrid RRF, and MMR on
all eight cases with the Ultra model; each had 1.000 accuracy, macro-F1, and
completion. The OpenRouter API then rate-limited parent-child generations: only
one of eight completed. Its retrieval metrics are usable; answer metrics are
incomplete and excluded from comparative claims.

`stage4_gpt4o_retrieval_variants.json` compares GPT-4o mini with parent-child,
OpenAI dense, and OpenAI dense+lexical hybrid. The corresponding GPT-4o TF-IDF
baseline is in Stage 2:

| Retrieval | Completed | Accuracy (8-case denominator) | Macro-F1 | Citation precision | MRR / nDCG@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF baseline | 8/8 | 0.875 | 0.8857 | 0.9375 | 0.9167 / 0.9375 |
| Parent-child | 8/8 | 0.750 | 0.7302 | 0.7917 | 0.9375 / 0.9539 |
| OpenAI dense | 7/8 | 0.750 | 0.7746 | 0.5476 | 0.9375 / 0.9539 |
| OpenAI hybrid | 8/8 | 1.000 | 1.000 | 0.7917 | 0.9375 / 0.9539 |

OpenAI dense had one `OpenAIConnectionError` on G07. Hybrid improved verdict
metrics on this run while lowering gold citation precision. No repeated runs
were made, so treat it as a promising result, not a settled winner.

## Stage 4/5 — Reranker, repeatability, and judges

Local BGE embeddings and cross-encoder reranking were blocked by missing
`torch`/`sentence_transformers`; the full optional package installation was
stopped after slow downloads. The OpenRouter quota also blocked completion of
the Ultra parent-child run. No DeepEval judge metrics or three-repeat variance
estimate were run. These remain explicit follow-ups; no reranker win is claimed.

## Application workflow and CI improvements (December 4, 2026)

The local dashboard now lets a researcher select quick, standard, or deep work
(1, 2, or up to 4 research rounds), source budget, and Markdown/PDF downloads.
Run records preserve that configuration and include stage timestamps, elapsed
time, source domain, and search/scrape measurements. Model spend remains marked
unavailable because no verified price table is bundled with the project.

Search results and fetched page text use bounded, in-process TTL caches. Defaults
are five minutes for search and fifteen minutes for page content; set either
`SEARCH_CACHE_TTL_SECONDS` or `SCRAPE_CACHE_TTL_SECONDS` to zero to disable that
cache. Cache contents are process-local and are not shared across restarts.

Added focused coverage for TTL expiry/eviction, repeated search and scrape cache
hits, run-option validation, checkpoint resume, and run cancellation. The
dashboard now persists graph checkpoints in a local SQLite database. A stopped
run becomes resumable between graph steps; a provider request already in flight
finishes before cancellation takes effect. Search/page caches and checkpoints
remain local to the dashboard process and data directory.

Scraping also preserves a page title and, when present, metadata-reported
publisher, author, and publication date from HTML meta tags, `time` elements,
JSON-LD, or Firecrawl metadata. Markdown reports and source cards label these as
page-reported metadata; no publisher reliability score is inferred.

The local Python 3.13 environment passed **84 tests** with one SQLite integration
test skipped because that environment did not yet have the new saver package.
GitHub Actions run 13 installed it and passed the real checkpoint integration
test. Both Python 3.11 and 3.13 jobs passed scoped Ruff, all **85 tests**, and the
evaluation contracts (case pass rate **1.000**). Project coverage was **67%**.
Repository-wide Ruff still reports 79 older findings in legacy modules outside
the scoped lint command. Earlier CI attempts found and fixed missing `scikit-learn`
and FastAPI dev dependencies and a preflight test path hardcoded to Windows.
