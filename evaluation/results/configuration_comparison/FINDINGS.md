## Measured evaluation and tuning — 1 December 2026

**Historical result:** the metrics below used the previous 10-case dataset. The current
eight-case dataset adds three harder edge cases and has a new four-case comparison split.
These historical scores do not measure the current dataset; rerun before comparing it.

Model: `gpt-4o-mini`. These are actual API predictions on ten authored synthetic
evidence packets. Gold verdicts and rationales were excluded from model requests.

| Evaluation | Examples | Accuracy | Macro-F1 | Evidence precision | Evidence recall | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original_baseline / all_10 | 10 | 70.0% | 0.576 | 91.7% | 100.0% | 2.36 |
| baseline / reserved_comparison_4 | 4 | 75.0% | 0.600 | 100.0% | 100.0% | 1.66 |
| selected / reserved_comparison_4 | 4 | 75.0% | 0.600 | 100.0% | 100.0% | 1.59 |
| exploratory_prompt / reused_all_10 | 10 | 100.0% | 1.000 | 91.7% | 100.0% | 2.51 |

### Eight-configuration development sweep

Selection used six examples only. The other four were reserved for the initial
baseline-versus-selected comparison. All ten remain a small, authored development
benchmark; they are not an independently adjudicated production evaluation.

| Prompt | Temperature | Evidence characters/source | Accuracy | Macro-F1 | Evidence precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.0 | 120 | 66.7% | 0.533 | 87.5% |
| baseline | 0.0 | 8000 | 66.7% | 0.556 | 87.5% |
| baseline | 0.2 | 120 | 66.7% | 0.533 | 87.5% |
| baseline | 0.2 | 8000 | 83.3% | 0.822 | 87.5% |
| evidence_first | 0.0 | 120 | 66.7% | 0.533 | 100.0% |
| evidence_first | 0.0 | 8000 | 66.7% | 0.556 | 87.5% |
| evidence_first | 0.2 | 120 | 66.7% | 0.533 | 87.5% |
| evidence_first | 0.2 | 8000 | 66.7% | 0.556 | 100.0% |

Development selection chose the baseline prompt, temperature 0.2, and an 8,000-character
evidence budget. On the reserved four examples it tied the original baseline at 75%
accuracy and 0.600 macro-F1. The evidence-first rewrite did not produce a reliable gain.

### Error analysis and exploratory prompt change

The original baseline misclassified all three insufficient-evidence examples as
contradicted. Its rationales treated the absence of a comparison, causal identification,
or held-out measurement as proof that the claim was false. The `abstention_first`
prompt explicitly requires affirmative opposing evidence for a contradiction.

After that revision, the reused ten examples scored 100% accuracy and 1.000 macro-F1,
versus 70% and 0.576 for the baseline. This is an **exploratory, post-error-analysis result**;
it is not a fresh holdout gain. There was one run per configuration, no seed-based
replication, and no significance or confidence-calibration claim. Latency is descriptive.

Both all-example runs had 100% valid citation IDs and 100% evidence recall; evidence
precision remained 91.7%, so correct verdicts did not eliminate extra evidence citations.
The original default is preserved. Try `FACT_CHECK_PROMPT=abstention_first` with
`TEMPERATURE=0` as an experimental setting, then validate it on newly labelled examples.

### Integration checks

- Automated tests: **48 passed** under the installed Python 3.13 Anaconda environment.
- Golden software contracts: **10/10 passed**, including five intended rejections.
- The initial live client exposed missing SOCKS support and an optional Brotli decoder
  incompatibility. Requirements now include SOCKS support, and model requests use gzip/deflate.
- DuckDuckGo returned no results for the live probe in this environment. Firecrawl search
  was added as a selectable backend; `auto` selects it when a Firecrawl key is configured.
- Live Firecrawl-backed pipeline status: **completed**. See the saved integration record.
- All five agents executed; retrieved 4 sources and checked 6 claims.
  Markdown and PDF exports succeeded in 154.3 seconds.
  This is a functional smoke test, not a factual-accuracy benchmark.
- [Example generated report](evaluation/results/configuration_comparison/live_example.md).

### Reproduce and inspect

```powershell
python -m pytest -q
python -m evaluation.run --mode contracts
python -m evaluation.run --mode live --prompt baseline --temperature 0 --evidence-chars 8000 --output evaluation/results/baseline-rerun
python -m evaluation.tune --output evaluation/results/tuning-rerun
python -m evaluation.run --mode live --prompt abstention_first --temperature 0 --evidence-chars 8000 --output evaluation/results/exploratory-rerun
```

The grid makes at most 56 model requests before retries; each all-example run adds ten.
These settings tune prompts and inference configuration, not model weights. The final
source limit and retrieval budgets are separate from this frozen-evidence experiment.

[Comparison CSV](evaluation/results/configuration_comparison/comparison.csv) ·
[Baseline predictions](evaluation/results/configuration_comparison/baseline.json) ·
[Complete grid and final comparison](evaluation/results/configuration_comparison/tuning/experiment.json) ·
[Exploratory predictions](evaluation/results/configuration_comparison/exploratory_prompt.json) ·
[Live pipeline record](evaluation/results/configuration_comparison/live_pipeline.json)

Earlier files documenting blocked runs are retained as historical records and superseded
by this dated comparison. No API keys, .env files, or private local configuration are included.
