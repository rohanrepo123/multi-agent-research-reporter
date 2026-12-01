"""Run with python -m evaluation.run --mode contracts|live."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from agents.fact_checker import fact_check
from models import Analysis, FactChecks, Report, Source
from reporting import render_report
from state import initial_state
from evaluation.metrics import semantic_metrics
from agents.prompts import PROMPTS

HERE = Path(__file__).resolve().parent


class NoSearch:
    def search(self, query, limit):
        return []


def fixture_state(topic, claim, sources):
    state = initial_state(topic)
    state["sources"] = {s["id"]: Source(
        id=s["id"], url=f"https://source-{i}.example/evidence", title="Synthetic evaluation evidence",
        content=s["text"], retrieved_at="2026-12-01T00:00:00+00:00",
    ) for i, s in enumerate(sources)}
    state["analysis"] = Analysis(summary="Evaluation claim", claims=[{
        "id": "C1", "text": claim, "source_ids": [sources[0]["id"]],
    }], gaps=[])
    return state


class ReplayModel:
    """Scripted adversarial responses. This is NOT a research-quality model."""
    def __init__(self, scenario):
        self.scenario = scenario

    def ask(self, schema, instruction, payload):
        scenario = self.scenario
        verdict = scenario if scenario in ("supported", "contradicted", "insufficient") else "supported"
        source_ids = ["S1", "S2"] if scenario == "two_host_confidence" else ["S1"]
        if scenario == "unknown_source":
            source_ids = ["fabricated"]
        if scenario in ("supported_without_evidence", "insufficient"):
            source_ids = []
        return FactChecks(checks=[{
            "claim_id": "C9" if scenario == "missing_claim" else "C1",
            "verdict": verdict, "confidence": 0.99,
            "rationale": "Scripted response for software contract testing only.",
            "source_ids": source_ids,
        }])


def evaluate_contract(case):
    scenario = case["scenario"]
    state = fixture_state("Synthetic contract test", "Model A has seven layers.", [
        {"id": "S1", "text": "Model A has seven layers."},
        {"id": "S2", "text": "An independent record confirms seven layers."},
    ])
    checks = {}
    stage = "fact_checker"
    observed = "accept"
    started = perf_counter()
    try:
        state.update(fact_check(state, ReplayModel(scenario), NoSearch(), None,
                               SimpleNamespace(max_sources=2, search_results=1)))
        check = state["fact_check_results"][0]
        ceiling = 0.49 if scenario == "insufficient" else (0.95 if scenario == "two_host_confidence" else 0.75)
        checks["confidence_ceiling"] = check.confidence <= ceiling
        stage = "writer"
        report = Report(title="Contract evaluation", sections=[{
            "heading": "Findings", "paragraphs": [{
                "text": "Injected citation [S999]" if scenario == "writer_citation_injection" else "Model A has seven layers.",
                "claim_ids": ["C999" if scenario == "unknown_writer_claim" else "C1"],
            }],
        }], limitations=["Synthetic fixture; not a factual research output."])
        rendered = render_report(report, state)
        checks["evidence_audit"] = "## Evidence audit" in rendered
        checks["source_references"] = all(f"[{sid}]: <" in rendered for sid in check.source_ids)
        checks["uncertainty_disclosure"] = check.verdict == "supported" or "Evidence caveat:" in rendered
    except ValueError as exc:
        # Only the intended guard/message counts; unrelated failures do not pass.
        expected_errors = {
            "unknown_source": ("fact_checker", "unknown source"),
            "missing_claim": ("fact_checker", "exactly one check"),
            "supported_without_evidence": ("fact_checker", "requires evidence"),
            "unknown_writer_claim": ("writer", "unknown claim"),
            "writer_citation_injection": ("writer", "unauthorized URL or citation"),
        }
        observed = "reject"
        expected_stage, fragment = expected_errors.get(scenario, ("none", "never"))
        checks["intended_guard"] = stage == expected_stage and fragment in str(exc)
    except Exception as exc:
        observed = "error"
        checks["unexpected_exception"] = False
        checks["error_type"] = type(exc).__name__
    return {"id": case["id"], "scenario": scenario, "expected": case["expected"],
            "observed": observed, "passed": observed == case["expected"] and all(v is True for v in checks.values()),
            "checks": checks, "latency_seconds": perf_counter() - started}


def run_live(gold, *, model=None, settings=None, prompt="baseline", evidence_chars=None):
    if model is None:
        from config import Settings
        from llm import StructuredModel

        model = StructuredModel(settings if settings is not None else Settings())
    predictions = []
    for example in gold:
        started = perf_counter()
        prediction = {"id": example["id"]}
        try:
            # Explicit projection: gold labels and rationale never reach the model.
            evidence = [{"id": source["id"], "text": source["text"][:evidence_chars]}
                        for source in example["sources"]]
            state = fixture_state(example["topic"], example["claim"], evidence)
            update = fact_check(state, model, NoSearch(), None,
                                SimpleNamespace(max_sources=len(evidence), search_results=1, fact_check_prompt=prompt))
            check = update["fact_check_results"][0]
            prediction.update(verdict=check.verdict, source_ids=check.source_ids,
                              confidence=check.confidence, rationale=check.rationale)
        except Exception as exc:
            prediction["error"] = type(exc).__name__
        prediction["latency_seconds"] = perf_counter() - started
        predictions.append(prediction)
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["contracts", "live"], default="contracts")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--prompt", choices=list(PROMPTS), default="baseline")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--evidence-chars", type=int, default=8000)
    args = parser.parse_args(argv)
    if not 0 <= args.temperature <= 2 or args.evidence_chars < 1:
        parser.error("Temperature must be between 0 and 2, and evidence-chars must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "contracts":
        gold = json.loads((HERE / "golden_contracts.json").read_text())
        rows = [evaluate_contract(case) for case in gold]
        accepted = [r for r in rows if r["expected"] == "accept"]
        rejected = [r for r in rows if r["expected"] == "reject"]
        result = {"mode": "offline_contracts", "model_quality_measured": False,
                  "metrics": {"case_pass_rate": sum(r["passed"] for r in rows) / len(rows),
                              "valid_fixture_acceptance": sum(r["passed"] for r in accepted) / len(accepted),
                              "invalid_fixture_rejection": sum(r["passed"] for r in rejected) / len(rejected)},
                  "cases": rows}
    else:
        gold = json.loads((HERE / "golden_research.json").read_text())
        try:
            from config import Settings
            rows = run_live(gold, settings=Settings(temperature=args.temperature),
                            prompt=args.prompt, evidence_chars=args.evidence_chars)
        except Exception as exc:
            status = {"status": "blocked", "model_quality_measured": False,
                      "reason": "Check provider configuration and installed dependencies.",
                      "error_type": type(exc).__name__}
            (args.output / "live_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(json.dumps(status, indent=2))
            return 2
        result = {"mode": "live_model_frozen_synthetic_evidence", "model_quality_measured": True,
                  "config": {"prompt": args.prompt, "temperature": args.temperature, "evidence_chars": args.evidence_chars},
                  "metrics": semantic_metrics(gold, rows), "predictions": rows}
    path = args.output / f"{args.mode}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Results: {path}")
    if args.mode == "contracts":
        return 0 if all(r["passed"] for r in rows) else 1
    metrics = result["metrics"]
    return 0 if (metrics["completion_rate"] == 1 and metrics["verdict_accuracy"] >= 0.8
                 and metrics["macro_f1"] >= 0.8 and metrics["evidence_precision_micro"] >= 0.9
                 and metrics["evidence_recall_micro"] >= 0.8 and metrics["citation_id_validity"] == 1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
