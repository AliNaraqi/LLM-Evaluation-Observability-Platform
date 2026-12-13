from __future__ import annotations

from app.core.schemas import MetricSet, StructuralMetrics

DEFAULT_STRUCTURAL_THRESHOLDS = {
    "empty_response_rate": 0.05,
    "truncation_rate": 0.05,
    "parsing_failure_rate": 0.05,
    "validation_failure_rate": 0.05,
}

DEFAULT_THRESHOLDS = {
    "context_precision": -0.05,
    "context_recall": -0.05,
    "faithfulness": -0.05,
    "answer_relevancy": -0.05,
    "factual_correctness": -0.05,
    "hallucination_score": 0.05,
}


def compare_metrics(
    current: MetricSet,
    baseline: MetricSet,
) -> tuple[dict[str, float], bool]:
    deltas = {
        name: round(getattr(current, name) - getattr(baseline, name), 6)
        for name in DEFAULT_THRESHOLDS
    }
    passed = all(
        deltas[name] <= threshold
        if name == "hallucination_score"
        else deltas[name] >= threshold
        for name, threshold in DEFAULT_THRESHOLDS.items()
    )
    return deltas, passed


def dataset_versions_compatible(current: dict[str, str], baseline: dict[str, str]) -> tuple[bool, str | None]:
    """Require the same dataset and corpus identity before comparing metrics."""
    for field in ("dataset_id", "dataset_version", "corpus_version"):
        if field not in baseline:
            return False, f"Baseline run is missing {field} dataset metadata"
        current_value = current.get(field)
        baseline_value = baseline.get(field)
        if current_value and baseline_value and current_value != baseline_value:
            return False, f"Incompatible {field}: current={current_value}, baseline={baseline_value}"

    current_fingerprint = current.get("dataset_fingerprint")
    baseline_fingerprint = baseline.get("dataset_fingerprint")
    if current_fingerprint and baseline_fingerprint and current_fingerprint != baseline_fingerprint:
        return False, "Incompatible dataset_fingerprint"

    current_corpus = current.get("corpus_fingerprint")
    baseline_corpus = baseline.get("corpus_fingerprint")
    if current_corpus and baseline_corpus and current_corpus != baseline_corpus:
        return False, "Incompatible corpus_fingerprint"
    return True, None


compare_dataset_versions = dataset_versions_compatible


def compare_structural_metrics(
    current: StructuralMetrics,
    baseline: StructuralMetrics,
) -> tuple[dict[str, float], bool]:
    deltas = {
        name: round(getattr(current, name) - getattr(baseline, name), 6)
        for name in DEFAULT_STRUCTURAL_THRESHOLDS
    }
    passed = all(
        deltas[name] <= threshold
        for name, threshold in DEFAULT_STRUCTURAL_THRESHOLDS.items()
    )
    return deltas, passed
