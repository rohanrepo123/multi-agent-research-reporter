import json

import pytest

from evaluation.run import HERE, run_live
from evaluation.tune import candidates, run_experiment, split_dataset
from models import FactChecks


def test_split_and_grid():
    plan = json.loads((HERE / "tuning_plan.json").read_text())
    gold = json.loads((HERE / "golden_research.json").read_text())
    dev, comparison = split_dataset(gold, plan)
    assert len(dev) == 6 and len(comparison) == 4
    assert len(candidates(plan)) == 8
    assert not {r["id"] for r in dev} & {r["id"] for r in comparison}
    plan["comparison_ids"][0] = plan["development_ids"][0]
    with pytest.raises(ValueError):
        split_dataset(gold, plan)


def test_labels_and_rationales_never_reach_model():
    class Spy:
        def ask(self, schema, instruction, payload):
            serialized = json.dumps(payload)
            assert "gold_verdict" not in serialized and "SECRET_GOLD_RATIONALE" not in serialized
            assert len(payload["sources"][0]["content"]) == 5
            return FactChecks(checks=[{
                "claim_id": "C1", "verdict": "insufficient", "confidence": 0.3,
                "rationale": "Truncated evidence", "source_ids": ["S1"],
            }])

    row = {"id": "X", "topic": "test", "claim": "test claim", "sources": [{"id": "S1", "text": "abcdefghi"}],
           "gold_verdict": "supported", "rationale": "SECRET_GOLD_RATIONALE"}
    prediction = run_live([row], model=Spy(), prompt="evidence_first", evidence_chars=5)
    assert prediction[0]["verdict"] == "insufficient"


def test_provider_outage_stops_sweep_before_selection():
    plan = json.loads((HERE / "tuning_plan.json").read_text())
    gold = json.loads((HERE / "golden_research.json").read_text())
    calls = []

    def fail(examples, config):
        calls.append([row["id"] for row in examples])
        return [{"id": row["id"], "error": "APIConnectionError", "latency_seconds": 0} for row in examples]

    result = run_experiment(gold, plan, fail, lambda result: None)
    assert len(calls) == 1
    assert result["status"] == "blocked_provider"
    assert result["selected_config"] is None
    assert result["final_comparison"] is None
