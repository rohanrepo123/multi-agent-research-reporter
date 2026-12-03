# Experiment plan: evidence based research pipeline

## Goal and limits

Compare the project's available chat models and retrieval configurations on the
same frozen, eight-case synthetic evidence set. The objective is to find which
changes improve retrieval and claim verification, while keeping success,
latency, and cost-related usage visible. These cases are authored development
fixtures, not independently adjudicated or representative production data.
Results must not be described as proof of real-world research quality.

## Preflight and repair (before measurements)

1. Remove DuckDuckGo from the application, dashboard, settings, dependencies,
   tests, and current documentation. Keep Tavily as the explicitly selected
   search provider; fail clearly when its key is missing.
2. Fix structured response validation so bounded retries carry schema feedback
   and the final failure reports a useful sanitized error. Preserve sources,
   warnings, and model/search measurements even when a later agent fails.
3. Repair stale test imports and split expectations so the checked-in tests
   match the actual implementation and the eight-case benchmark.
4. Run offline contracts, all offline tests, lint, dependency/preflight checks,
   and local HTTP/UI checks where the required tools are installed. Record every
   failure and limitation before running model experiments.

## Fixed evaluation set and controls

- Dataset: `evaluation/golden_research.json`, exactly eight frozen cases. Do not
  add cases or tune labels during this experiment.
- Evidence: each case's supplied sources only; no web search in the benchmark.
- Retrieval cutoff: k=3 for the primary comparison; report k and corpus size.
- Sampling: temperature 0; one pass per configuration initially. Repeat only
  the baseline and leading configuration three times if quotas allow.
- Comparisons: change one factor at a time. Model comparisons share TF-IDF;
  retrieval comparisons share one fixed chat model; reranker comparisons share
  the same dense/hybrid candidate set. Compare a combined winner only after
  those ablations.
- Missing calls count as failures in completion rate; never calculate accuracy
  only from successful rows without also showing completion rate.
- Save configuration, dataset/code fingerprint, raw per-case outputs, timestamps,
  error class, and aggregate metrics locally. Never save credentials.

## Stages, gates, and measurements

### Stage 0 — Repair and baseline readiness

Run the offline regression suite and environment preflight. Gate: all offline
contracts and tests pass; provider credentials and each selected architecture's
dependencies are present before its live run.

### Stage 1 — Retrieval only

Run TF-IDF, hybrid lexical RRF, diversity/MMR, parent-child, OpenAI dense,
OpenAI+lexical hybrid, local BGE dense, BGE+lexical hybrid, and the available
cross-encoder reranking variants over the same eight cases. Record source recall
and precision@3, MRR, nDCG@3, retrieval latency, cache/cold setup time, and
architecture failures. Retrieval-only scores do not require chat calls. Skip a
paid embedding service or model download if preflight says unavailable; document
the exact blocker and do not substitute another model silently.

### Stage 2 — Chat model baseline and model ablation

Establish the baseline with the default accessible chat model and TF-IDF.
Evaluate every configured model on those same eight retrieved contexts. Report
verdict accuracy, macro-F1, completion rate, citation precision/recall and
validity, mean/p95 latency, first-event/first-content timing, token usage, and
per-case errors. Provider failures remain in the denominator for completion.

### Stage 3 — Retrieval impact with a fixed model

Use the Stage 2 baseline model and compare each retrieval strategy at k=3.
Report all retrieval measures plus the answer/citation/latency measures above.
This estimates pipeline impact for this model and authored case set only.

### Stage 4 — Reranker and combined configuration

Compare the same candidate pool before and after reranking; then test the best
supported retrieval strategy with the best supported chat model. Do not select
the winner on accuracy alone: show coverage, error rate, latency, and tokens.

### Stage 5 — Repeatability and optional judge metrics

Repeat baseline and the leading configuration three times if API quota permits.
Optional DeepEval scores (faithfulness, answer relevancy, contextual recall)
must include judge identity and completed count; judge scores are secondary and
may share family bias. Keep unavailable scores null, not zero.

## Reporting and decision rules

- Primary quality: macro-F1 and verdict accuracy, paired per case.
- Evidence quality: retrieval recall/precision@3, MRR, nDCG@3, citation
  precision/recall, and citation-ID validity.
- Reliability: completion rate, provider/retrieval failure counts and classes.
- Efficiency: retrieval setup and per-query time, mean/p95 generation latency,
  first-event/first-content timing, and provider-reported token usage. Do not
  estimate dollar costs unless exact current provider rates are cited and used.
- Preserve the TF-IDF baseline and show absolute values and deltas. With only
  eight authored cases, treat differences as descriptive, not statistically
  significant. Call out ties, regressions, incomplete rows, and unavailable
  configurations.
- After results are reviewed, update README with the experiment scope, best
  measured configuration, important regressions/failures, and limitations; link
  this plan and the full results log.

## Execution checklist

- [x] Repair application and test collection issues.
- [x] Offline validation and preflight results recorded.
- [x] Stage 1 lexical and OpenAI retrieval-only matrices saved; BGE blocked by missing dependencies.
- [x] Stage 2 all-model TF-IDF matrix saved; failures retained in denominator.
- [x] Stage 3 fixed-model retrieval comparison saved; parent-child generation partially blocked by OpenRouter rate limits.
- [x] Stage 4 GPT-4o mini/OpenAI hybrid comparison saved; local cross-encoder reranking blocked by missing dependencies.
- [x] Stage 5 repeatability and optional judge limits recorded; no repeats or judge scores run.
- [x] README findings match saved results and state the benchmark limitations.
