"""Explicit denominators; missing predictions count as incorrect, never skipped."""
from statistics import mean

LABELS = ("supported", "contradicted", "insufficient")


def semantic_metrics(gold, predictions):
    by_id = {p["id"]: p for p in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Duplicate prediction IDs.")
    if set(by_id) - {row["id"] for row in gold}:
        raise ValueError("Prediction IDs not present in dataset.")
    confusion = {label: {other: 0 for other in (*LABELS, "error")} for label in LABELS}
    tp = fp = fn = valid_ids = returned_ids = 0
    for row in gold:
        prediction = by_id.get(row["id"], {})
        verdict = prediction.get("verdict", "error")
        verdict = verdict if verdict in LABELS else "error"
        confusion[row["gold_verdict"]][verdict] += 1
        expected = set(row["gold_source_ids"])
        actual = set(prediction.get("source_ids", []))
        available = {s["id"] for s in row["sources"]}
        tp += len(expected & actual)
        fp += len(actual - expected)
        fn += len(expected - actual)
        valid_ids += len(actual & available)
        returned_ids += len(actual)
    f1s = []
    for label in LABELS:
        correct = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in LABELS if other != label)
        false_negative = sum(n for other, n in confusion[label].items() if other != label)
        denominator = 2 * correct + false_positive + false_negative
        f1s.append(2 * correct / denominator if denominator else 0.0)
    n = len(gold)
    return {
        "examples": n,
        "verdict_accuracy": sum(confusion[label][label] for label in LABELS) / n,
        "macro_f1": mean(f1s),
        "evidence_precision_micro": tp / (tp + fp) if tp + fp else 0.0,
        "evidence_recall_micro": tp / (tp + fn) if tp + fn else 0.0,
        "citation_id_validity": valid_ids / returned_ids if returned_ids else None,
        "completion_rate": sum(p.get("verdict") in LABELS for p in by_id.values()) / n,
        "latency_seconds_mean": mean([p["latency_seconds"] for p in predictions]) if predictions else None,
        "confusion_matrix": confusion,
    }
