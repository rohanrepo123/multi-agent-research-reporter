# Current validation — 1 December 2026

See README and `evaluation/results/configuration_comparison/` for current measured results.

- 48 automated tests and 10/10 golden contract scenarios passed on Anaconda Python 3.13.
- Live baseline: 70% accuracy and 0.576 macro-F1 on ten synthetic examples.
- Eight configurations evaluated on six development cases; baseline and selected
  configuration tied at 75% on four reserved comparison cases.
- Revised abstention prompt reached 100% on the reused ten cases. This exploratory
  result does not establish independent generalization.
- Firecrawl-backed full pipeline completed with four sources, six checked claims,
  and successful Markdown and PDF exports.
- Transport fixes include SOCKS support and compatible compression settings.
- Fresh-environment installation and remote CI execution are not verified by these results.
- D: remains read-only to this session; latest changes are in the GitHub publishing snapshot.
  Private .env and .env.txt files were excluded.

The notes below are historical and are superseded by the current results above.

# Historical validation and delivery notes

The D: checkout was readable but this session's filesystem policy denied writes.
Implementation was staged separately; the original checkout was not modified.

## Verified

- Python syntax compilation succeeded.
- 43 offline tests passed: graph execution, dynamic routing/research loops,
  citation integrity, evidence failures, URL restrictions, payload limits,
  Markdown/PDF export, and overwrite protection.
- The ten golden software-contract scenarios passed: five valid responses accepted,
  five invalid responses rejected by the intended guard. See evaluation/results.
- Ten labelled synthetic evidence examples and predefined semantic metrics were
  added. Live model accuracy/F1 evaluation is blocked by missing API credentials.
- Tests used installed LangGraph 1.2.24, langchain-core 1.8.4,
  langchain-openai 1.8.5, Pydantic 2.12.5, pytest 9.0.3, and ReportLab 4.4.4.

## Environment limits

- A fresh pip install failed because package-index DNS/network access was blocked.
- Tests ran on Python 3.14 with preinstalled packages; the pure-Python ReportLab
  package was loaded from an existing Python 3.13 package directory. LangChain
  emitted a Pydantic-v1 compatibility warning under 3.14. Prefer a clean Python
  3.11-3.13 environment for the application.
- Live OpenAI, DuckDuckGo, and Firecrawl integration was not exercised.
- Live evaluation startup correctly reported a blocked configuration: the installed
  dotenv package could not satisfy pydantic-settings imports. The recommended clean
  environment still needs dependency installation, plus an OpenAI API key.
- Ruff was not installed, so the optional lint command was not run.
- Offline tests establish control-flow and integrity behavior, not research accuracy
  or production readiness under real traffic.

## Apply the prepared refactor

The companion `research-report-generator.patch` targets the original app directory
inside `awesome-llm-apps`. From the repository root, with the patch's actual path:

```powershell
git apply --check "PATH\research-report-generator.patch"
git apply "PATH\research-report-generator.patch"
```

The check detects incompatible changes before application. Alternatively, reopen
`D:\New Project\awesome-llm-apps` as a writable workspace and have the prepared changes
applied there. Do not blindly replace files if you have edited the original app.

Then follow README setup, add your API key to `.env`, and run a small real topic.
Keep the upstream repository's root license. The standalone folder includes a copy.
