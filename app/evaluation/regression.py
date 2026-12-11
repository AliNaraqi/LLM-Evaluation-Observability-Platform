from __future__ import annotations

from app.core.schemas import MetricSet

DEFAULT_THRESHOLDS = {
    "context_precision": -0.05,
    "context_recall": -0.05,
    "faithfulness": -0.05,
    "answer_relevancy": -0.05,
    "factual_correctness": -0.05,
}


def compare_metrics(
    current: MetricSet,
    baseline: MetricSet,
) -> tuple[dict[str, float], bool]:
    deltas = {
        name: round(getattr(current, name) - getattr(baseline, name), 6)
        for name in DEFAULT_THRESHOLDS
    }
    passed = all(deltas[name] >= threshold for name, threshold in DEFAULT_THRESHOLDS.items())
    return deltas, passed
