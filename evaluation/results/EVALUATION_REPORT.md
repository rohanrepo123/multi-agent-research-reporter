# Evaluation results

Date: 1 December 2026

## Executed checks

- Automated test suite: **43 passed**, one Python 3.14 compatibility warning.
- Golden software-contract evaluation: **10/10 passed**.
- Valid fixture acceptance: **5/5**.
- Invalid fixture rejection: **5/5**.

| Case | Scenario | Expected | Observed | Passed |
| --- | --- | --- | --- | --- |
| R01 | supported | accept | accept | True |
| R02 | contradicted | accept | accept | True |
| R03 | insufficient | accept | accept | True |
| R04 | single_host_confidence | accept | accept | True |
| R05 | two_host_confidence | accept | accept | True |
| R06 | unknown_source | reject | reject | True |
| R07 | missing_claim | reject | reject | True |
| R08 | supported_without_evidence | reject | reject | True |
| R09 | unknown_writer_claim | reject | reject | True |
| R10 | writer_citation_injection | reject | reject | True |

These are deterministic software-contract results using scripted provider responses.
They do not measure LLM reasoning accuracy, web retrieval quality, or report factuality.

## Model-quality evaluation

Status: **not run**. No OPENAI_API_KEY or project .env is configured.
At the time of this report, the ten-case synthetic dataset had not been evaluated live.
The current eight-case dataset supersedes that draft and has three added edge cases.
Gold labels and rationales remain withheld from model requests. Current accuracy,
macro-F1, evidence precision/recall, and live latency are **unmeasured**, not zero and
not assumed to pass.

A live-startup smoke check also returned a blocked status because the preinstalled
dotenv package could not satisfy pydantic-settings imports. Install requirements in
a clean Python 3.11-3.13 environment before the live benchmark.

## Delivery limitation

Creating D:\Multi-Agent-Research-Report-Generator was denied by this session's filesystem policy.
The project remains staged in the current writable workspace. Install-On-D.ps1 can be run
locally after extracting the project; it refuses a nonempty target to protect existing files.
