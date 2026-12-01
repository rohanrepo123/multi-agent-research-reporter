"""Reproducible model/prompt grid with development-only selection and final comparison."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

from agents.prompts import PROMPTS
from evaluation.metrics import semantic_metrics
from evaluation.run import HERE, run_live


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(plan):
    return [{"prompt": p, "temperature": t, "evidence_chars": e}
            for p, t, e in itertools.product(plan["prompts"], plan["temperatures"], plan["evidence_char_limits"])]


def split_dataset(gold, plan):
    by_id = {row["id"]: row for row in gold}
    dev, comparison = plan["development_ids"], plan["comparison_ids"]
    if len(by_id) != len(gold) or len(set(dev + comparison)) != len(dev + comparison):
        raise ValueError("Duplicate or overlapping split IDs.")
    if set(dev + comparison) != set(by_id):
        raise ValueError("Splits must partition the dataset exactly.")
    return [by_id[i] for i in dev], [by_id[i] for i in comparison]


def select_candidate(runs):
    eligible = [r for r in runs if r["metrics"]["completion_rate"] == 1
                and r["metrics"]["citation_id_validity"] == 1]
    if not eligible:
        return None

    def rank(run):
        m, c = run["metrics"], run["config"]
        return (m["macro_f1"], m["verdict_accuracy"], m["evidence_recall_micro"],
                m["evidence_precision_micro"], c["prompt"] == "baseline",
                -c["temperature"], c["evidence_chars"])

    return max(eligible, key=rank)


def blocked_reason(exc):
    # Never serialize exception messages, Settings repr, or credentials.
    if isinstance(exc, ImportError):
        return "Dependency import failed; install requirements in a clean Python 3.11-3.13 environment."
    return "Provider configuration failed; configure OPENAI_API_KEY in .env and check settings."


def run_experiment(gold, plan, evaluate, checkpoint):
    dev, comparison = split_dataset(gold, plan)
    result = {"status": "running", "development_ids": plan["development_ids"],
              "comparison_ids": plan["comparison_ids"], "development_runs": [],
              "selected_config": None, "final_comparison": None}
    for config in candidates(plan):
        predictions = evaluate(dev, config)
        result["development_runs"].append({"config": config, "predictions": predictions,
                                           "metrics": semantic_metrics(dev, predictions)})
        checkpoint(result)
        # Stop wasting calls on a complete outage/authentication failure.
        if all("error" in prediction for prediction in predictions):
            result["status"] = "blocked_provider"
            checkpoint(result)
            return result
    selected = select_candidate(result["development_runs"])
    if selected is None:
        result["status"] = "no_eligible_candidate"
    else:
        result["selected_config"] = selected["config"]
        baseline_predictions = evaluate(comparison, plan["baseline"])
        chosen_predictions = (baseline_predictions if selected["config"] == plan["baseline"]
                              else evaluate(comparison, selected["config"]))
        result["final_comparison"] = {
            "baseline": {"metrics": semantic_metrics(comparison, baseline_predictions),
                         "predictions": baseline_predictions},
            "selected": {"metrics": semantic_metrics(comparison, chosen_predictions),
                         "predictions": chosen_predictions},
        }
        result["status"] = ("completed" if all(
            v["metrics"]["completion_rate"] == 1 for v in result["final_comparison"].values()
        ) else "comparison_incomplete")
    checkpoint(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "tuning")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    plan = json.loads((HERE / "tuning_plan.json").read_text())
    gold = json.loads((HERE / "golden_research.json").read_text())
    split_dataset(gold, plan)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"created_at": datetime.now(timezone.utc).isoformat(),
                "dataset_sha256": digest(HERE / "golden_research.json"),
                "plan_sha256": digest(HERE / "tuning_plan.json"),
                "prompt_sha256": {name: hashlib.sha256(value.encode()).hexdigest() for name, value in PROMPTS.items()},
                "plan": plan, "model_quality_measured": False}

    def save(result):
        payload = {**metadata, **result}
        temporary = args.output / "experiment.tmp"
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(args.output / "experiment.json")

    if args.plan_only:
        save({"status": "plan_only", "candidates": candidates(plan)})
        print("Prepared 8 candidates; no model calls made.")
        return 0
    try:
        from config import Settings
        from llm import StructuredModel

        settings = Settings()
        metadata["model"] = settings.openai_model
    except Exception as exc:
        save({"status": "blocked_configuration", "reason": blocked_reason(exc),
              "error_type": type(exc).__name__, "selected_config": None})
        print(blocked_reason(exc))
        return 2

    def evaluate(examples, config):
        tuned = settings.model_copy(update={"temperature": config["temperature"]})
        model = StructuredModel(tuned)
        predictions = run_live(examples, model=model, prompt=config["prompt"], evidence_chars=config["evidence_chars"])
        if any("verdict" in p for p in predictions):
            metadata["model_quality_measured"] = True
        return predictions

    result = run_experiment(gold, plan, evaluate, save)
    print(json.dumps({"status": result["status"], "selected_config": result["selected_config"]}, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
