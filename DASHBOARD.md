# Research Atlas dashboard

See [EXPERIMENTS.md](EXPERIMENTS.md) for the current four-model setup, seven retrieval configurations, metrics, and run commands.

Start with `./Start-Dashboard.ps1`, then open http://127.0.0.1:8765.
Research uses LangGraph and LangChain with selectable OpenRouter, Groq, or OpenAI models and Tavily/Firecrawl search. Evaluations run through `python -m evaluation.provider_benchmark`; the dashboard reads saved results.
