# Start and watch evaluations

From PowerShell in this project folder:

```powershell
.\Setup-Evaluation.ps1
.\Start-Evaluation.ps1
```

Open http://127.0.0.1:8766. Select models and retrieval strategies, then start. The default is one Lightning/TF-IDF case. The timeline shows index initialization, embedding calls, retrieved passages, model call start/completion, quality scoring, failures, and completion. Polling updates once per second. There is no token-by-token output or hidden reasoning display. Saved runs survive a UI restart; unfinished processes are marked interrupted. Stop terminates the worker; already checkpointed results remain. JSON export includes events and results.

Setup uses Python 3.13 in .venv with binary wheels and excludes global user packages. Python 3.14's experimental global NumPy build caused the reported warnings; direct benchmark execution on 3.14 now exits with setup instructions before importing NumPy. UI startup uses only the standard library, so dependency errors appear in its timeline instead of closing the UI. The worker checks NumPy, scikit-learn, and provider packages before starting. Network/DNS access is needed to install packages and download model weights.

The UI binds only to localhost, checks Host/Origin, accepts allowlisted models and strategies, and permits one active worker. Its outputs live under evaluation/ui_runs/<run-id>; CLI comparison results remain separate.

# Provider and retrieval experiment

Run from this folder using Python 3.11-3.13:

```powershell
python -m pip install -r requirements-evaluation.txt
python dashboard.py
```

The dashboard model selector supports these exact model IDs:
- OpenRouter: `nvidia/nemotron-3-ultra-550b-a55b:free`
- OpenRouter: `nvidia/nemotron-3.5-lightning:free`
- Groq: `openai/gpt-oss-120b`
- OpenAI: `gpt-4o-mini` (paid API)

Set OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, and at least one of TAVILY_API_KEY or FIRECRAWL_API_KEY in your existing private .env. No keys are displayed in the UI. Availability and free quotas are provider-controlled; selecting a model never switches to another model automatically.

Research runs use LangGraph agents with LangChain chat clients. Choose Tavily,
Firecrawl, or their combined ranked results. DuckDuckGo has been removed.
Failed search providers and model call measurements are retained in run JSON.
Hybrid mode uses whichever configured providers have keys and records skipped
providers; it requires at least one of the two keys.

The new comparison is separate from the legacy lexical benchmark:

```powershell
# Small check of all four chat models
python -m evaluation.provider_benchmark --limit 1 --architectures tfidf --output evaluation/results/provider_smoke.json
# Full matched experiment: 4 models x 10 retrieval configurations x 8 cases
python -m evaluation.provider_benchmark
# Add DeepEval faithfulness, answer relevancy and contextual recall
python -m evaluation.provider_benchmark --quality --output evaluation/results/quality_benchmark.json
# Repeat measurements to assess latency variation
python -m evaluation.provider_benchmark --repeats 3 --output evaluation/results/repeated_benchmark.json
```

The dashboard displays `evaluation/results/provider_benchmark.json`. Choose that output explicitly for the quality/repeated run if desired. A changed configuration requires --fresh or a new output. Incomplete generations and metrics resume. Judge defaults to Lightning; --judge selects any configured model. No default paid judge fallback.

Baseline: TF-IDF. For each embedding provider, compare cosine dense retrieval, dense + lexical reciprocal-rank fusion, and hybrid retrieval + local BGE cross-encoder reranking (10 candidates). OpenAI uses text-embedding-3-small; local CPU embedding uses BAAI/bge-small-en-v1.5, with query instruction. Reranking uses BAAI/bge-reranker-base. First local use downloads weights. OpenAI embedding and chat calls are billed; retrieval-only can still call the embedding API. Document vectors are cached with a corpus hash. Query embeddings are included in retrieval timing. Cold loading is included and separately annotated in index_setup.

Metrics: recall/precision at k, MRR, nDCG, gold citation precision/recall, verdict accuracy (all cases, including failed generations), macro-F1, generation success rate, mean/p95 latency, first stream event (TFR), first visible content chunk (TTFT), and provider-reported output tokens per total generation second. Missing usage remains null. Deltas against TF-IDF appear in JSON. A stream chunk may contain multiple tokens; TTFT is a client-observed approximation. These are controlled claim-verification cases, not a validation of real-world research reports. Web sources remain outside the frozen test corpus so changing search results cannot confound model/retriever comparisons.

The historical configuration-comparison report records earlier provider failures.
Current eight-case measurements and per-case failures are in
`evaluation/results/experiments/` and summarized in README. Existing vendored
DeepEval/Sentry versions may conflict; pytest disables DeepEval's unrelated
autoloader by default while the evaluation CLI imports DeepEval directly when
requested.

Setup defaults to core dependencies. Use `./Setup-Evaluation.ps1 -Full` for local BGE/reranking and DeepEval. Downloads/extraction and Hugging Face weights use the project drive; pip caching persists in .pip-cache on D:. Restart Evaluation Studio after changing its environment settings.

## Feature checks and repair

Setup runs check_environment.py directly, avoiding PowerShell inline Python quoting. Core: Setup-Evaluation.ps1; quality scoring: Setup-Evaluation.ps1 -Quality; local embeddings and reranking plus quality: Setup-Evaluation.ps1 -Full. Installed packages are reused and pip caches completed downloads under the project on D:. Model weights and temporary files also use D:.

Before each UI worker starts, its selected feature imports and required API keys are checked. Missing modules produce a named dependency error and a repair command, with status blocked before any model requests. Module import errors, missing keys, and external provider availability are distinct; the check cannot guarantee a remote model will be online or have quota. Restart the Evaluation Studio process after code updates.
