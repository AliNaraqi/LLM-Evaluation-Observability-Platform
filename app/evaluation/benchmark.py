from __future__ import annotations

from collections.abc import Iterable, Mapping


def pearson_correlation(predicted: Iterable[float], labelled: Iterable[float]) -> float:
    x = list(predicted)
    y = list(labelled)
    if len(x) != len(y) or not x:
        raise ValueError("predicted and labelled values must have equal non-zero lengths")
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    numerator = sum((left - mean_x) * (right - mean_y) for left, right in zip(x, y))
    denominator_left = sum((left - mean_x) ** 2 for left in x)
    denominator_right = sum((right - mean_y) ** 2 for right in y)
    denominator = (denominator_left * denominator_right) ** 0.5
    return round(numerator / denominator, 6) if denominator else 0.0


def benchmark_against_human_labels(
    predicted: Mapping[str, Iterable[float]],
    labelled: Mapping[str, Iterable[float]],
) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for metric, predicted_values in predicted.items():
        if metric not in labelled:
            continue
        predicted_list = list(predicted_values)
        labelled_list = list(labelled[metric])
        if len(predicted_list) != len(labelled_list):
            raise ValueError(f"Length mismatch for metric {metric}")
        mae = (
            sum(abs(left - right) for left, right in zip(predicted_list, labelled_list))
            / len(predicted_list)
            if predicted_list
            else 0.0
        )
        agreement = (
            sum(left == right for left, right in zip(predicted_list, labelled_list))
            / len(predicted_list)
            if predicted_list
            else 0.0
        )
        report[metric] = {
            "mae": round(mae, 6),
            "agreement": round(agreement, 6),
            "correlation": pearson_correlation(predicted_list, labelled_list),
        }
    return report


validate_against_human_labels = benchmark_against_human_labels
