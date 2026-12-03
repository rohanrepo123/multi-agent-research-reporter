# Evaluation protocol (defined before execution)

Two datasets answer different questions. Do not report offline fixture scores as
LLM accuracy, factual correctness, or live research quality.

## 1. Offline software contracts: 10 golden scenarios

`golden_contracts.json` fixes the expected accept/reject outcome for ten valid and
adversarial agent responses. The harness exercises the real fact-check validation,
confidence caps, and report renderer. Responses come from a scripted replay model.
This complements the separate tests that execute the full LangGraph workflow.

| Metric | Definition | Required threshold |
| --- | --- | --- |
| Case pass rate | Cases meeting the expected outcome AND all checks / 10 | 100% |
| Valid fixture acceptance | Valid cases accepted with correct citations, audit, confidence, and uncertainty treatment / 5 | 100% |
| Invalid fixture rejection | Invalid cases rejected by the specific intended guard / 5 | 100% |

The harness does not count an arbitrary exception as successful rejection.
Offline latency is fixture execution time, not service latency.

```powershell
python -m evaluation.run --mode contracts
```

## 2. Evidence-grounded model evaluation: 8 labelled examples

`golden_research.json` contains synthetic, explicitly fictional evidence packets,
claims, human-readable label rationales, and required evidence IDs. There are
2 supported, 3 contradicted, and 3 insufficient-evidence claims. Cases cover dated
evidence, corroboration, prompt injection, causality, generalization, weighted
aggregation across unequal groups, subgroup-versus-overall reversals, and confidence
intervals that include no effect. The last four IDs (G10-G13) form a reserved
comparison split; G11-G13 are the newly added edge cases.

Labels were authored for this development task, not independently adjudicated.
This is a small development benchmark, not a statistically representative or
held-out production test set. The four-case comparison split is small and comes from
the same authored dataset; do not describe it as independent production validation.
Do not tune on it and then claim held-out accuracy.

The live runner calls the application's actual fact-checker with an OpenAI model
and frozen evidence. It sends only topic, claim, and evidence—not labels or gold
rationales. Search is disabled to keep evaluation reproducible. Thus it evaluates
fact-check reasoning and evidence selection, not retrieval or full-report quality.

| Metric | Definition | Preliminary target |
| --- | --- | --- |
| Verdict accuracy | Correct labels / all 8 examples; errors count as wrong | >= 0.875 (7/8) |
| Macro-F1 | Mean F1 over supported, contradicted, insufficient | >= 0.80 |
| Evidence precision | Correct selected gold IDs / all selected IDs (micro) | >= 0.90 |
| Evidence recall | Correct selected gold IDs / all required gold IDs (micro) | >= 0.80 |
| Citation ID validity | Returned IDs present in supplied evidence / returned IDs | 1.00 |
| Completion rate | Valid predictions / all examples | 1.00 |
| Mean latency | Wall-clock seconds per example, including failures/retries | Report only |

A confusion matrix includes an `error` column. Empty citation output gives
undefined ID validity (`null`) and zero precision; missing evidence still reduces
recall. Confidence is not calibrated, so no misleading Brier score is reported.
Evidence precision measures agreement with gold evidence selection, not entailment.

```powershell
# Set OPENAI_API_KEY in .env first. Makes up to 8 model calls plus bounded retries.
python -m evaluation.run --mode live
```

Results are written under `evaluation/results/`. A live run fails its quality gate
if any predefined threshold is missed. This small benchmark cannot justify a
production-readiness claim even if all thresholds pass. Add independent annotations,
larger topic coverage, end-to-end retrieval relevance, claim coverage, and human
report-quality reviews before making that claim.

Existing files under `evaluation/results/configuration_comparison/` report the prior
10-case dataset and are retained as historical results. They are not scores for the
current eight-case dataset; rerun the benchmark before making current comparisons.
