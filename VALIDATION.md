# Validation record

## Offline checks

- Full test suite: latest run result is tracked in `EXPERIMENT_LOG.md`.
- Ten golden software-contract cases passed (100%).
- Python syntax compilation passed.
- Dashboard API tests passed in the full suite with local loopback access.
- `git diff --check` is run before delivery. Ruff was not installed in the
  available runtime, and Playwright/Edge browser automation was not run.

## Live experiments

- Four chat models were evaluated on the eight-case TF-IDF baseline. Provider
  failures remain in the all-case accuracy denominator.
- Lexical and OpenAI dense retrieval were tested on the frozen corpus; GPT-4o
  mini and Nemotron 3 Ultra were used for matched retrieval ablations.
- Local BGE embeddings and cross-encoder reranking were not run because
  `torch` and `sentence_transformers` were unavailable. Their optional package
  installation was stopped after extremely slow downloads.
- The OpenRouter API rate-limited part of the Ultra parent-child run. These
  incomplete generations are identified in the result JSON and experiment log.
- The dataset contains eight authored synthetic cases. Scores are descriptive
  development results, not independent or production validation.
