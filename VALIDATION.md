# Validation and delivery notes

The D: checkout was readable but this session's filesystem policy denied writes.
Implementation was staged separately; the original checkout was not modified.

## Verified

- Python syntax compilation succeeded.
- 43 offline tests passed: graph execution, dynamic routing/research loops,
  citation integrity, evidence failures, URL restrictions, payload limits,
  Markdown/PDF export, and overwrite protection.
- The ten golden software-contract scenarios passed: five valid responses accepted,
  five invalid responses rejected by the intended guard. See evaluation/results.
- The initial benchmark had ten labelled synthetic evidence examples. It has since
  been revised to eight cases with three harder aggregation and uncertainty edge cases.
  Historical run notes refer to the earlier dataset version.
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
