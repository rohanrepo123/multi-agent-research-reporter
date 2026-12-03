# Research Atlas dashboard

See [EXPERIMENTS.md](EXPERIMENTS.md) for the current four-model setup, seven retrieval configurations, metrics, and run commands.

Start with `./Start-Dashboard.ps1`, then open http://127.0.0.1:8765.
Research uses LangGraph and LangChain with selectable OpenRouter, Groq, or OpenAI models and Tavily/Firecrawl search. Evaluations run through `python -m evaluation.provider_benchmark`; the dashboard reads saved results.

Research runs offer quick, standard, and deep budgets and save their selected
configuration, stage timings, source domains, and retrieval measurements. The
dashboard stores LangGraph checkpoints in `reports/runs/checkpoints.sqlite`;
interrupted runs can resume from the most recent completed graph step. Cancel
requests take effect between steps, after any active provider request returns.
Run and checkpoint files remain local and are excluded from Git.

Source cards include the validated domain, retrieval time, and page-reported
publication date, author, and publisher when a page exposes that metadata. These
fields are source-provided context, not independent reliability scores.
