import json

import pytest

from evaluation.metrics import semantic_metrics
from evaluation.run import HERE, evaluate_contract


def test_metrics_penalize_errors_and_fabricated_evidence():
    gold = [{"id": str(i), "gold_verdict": label, "gold_source_ids": ["S1"],
             "sources": [{"id": "S1"}]} for i, label in enumerate(
                 ["supported", "contradicted", "insufficient"])]
    predictions = [
        {"id": "0", "verdict": "supported", "source_ids": ["S1"], "latency_seconds": 1},
        {"id": "1", "verdict": "supported", "source_ids": ["S999"], "latency_seconds": 2},
        {"id": "2", "error": "TimeoutError", "latency_seconds": 3},
    ]
    metrics = semantic_metrics(gold, predictions)
    assert metrics["verdict_accuracy"] == pytest.approx(1 / 3)
    assert metrics["macro_f1"] == pytest.approx(2 / 9)
    assert metrics["evidence_precision_micro"] == 0.5
    assert metrics["evidence_recall_micro"] == pytest.approx(1 / 3)
    assert metrics["citation_id_validity"] == 0.5
    assert metrics["completion_rate"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"]["insufficient"]["error"] == 1
    assert metrics["latency_seconds_mean"] == 2


def test_missing_predictions_are_not_dropped():
    gold = [{"id": "1", "gold_verdict": "supported", "gold_source_ids": ["S1"], "sources": [{"id": "S1"}]}]
    metrics = semantic_metrics(gold, [])
    assert metrics["verdict_accuracy"] == 0
    assert metrics["evidence_recall_micro"] == 0
    assert metrics["citation_id_validity"] is None


def test_dataset_integrity():
    gold = json.loads((HERE / "golden_research.json").read_text())
    assert len(gold) == 10 and len({row["id"] for row in gold}) == 10
    for row in gold:
        assert set(row["gold_source_ids"]) <= {source["id"] for source in row["sources"]}
        assert row["gold_verdict"] in {"supported", "contradicted", "insufficient"}


@pytest.mark.parametrize("case", json.loads((HERE / "golden_contracts.json").read_text()), ids=lambda c: c["id"])
def test_golden_contract(case):
    assert evaluate_contract(case)["passed"]
