from app.core.schemas import MetricSet
from app.evaluation.regression import compare_metrics


def test_metric_regression_passes_small_drop():
    baseline = MetricSet(context_precision=.8, context_recall=.8, faithfulness=.8,
                         answer_relevancy=.8, factual_correctness=.8)
    current = MetricSet(context_precision=.78, context_recall=.81, faithfulness=.82,
                        answer_relevancy=.79, factual_correctness=.77)
    deltas, passed = compare_metrics(current, baseline)
    assert deltas["factual_correctness"] == -0.03
    assert passed is True


def test_metric_regression_fails_large_drop():
    baseline = MetricSet(context_precision=.9, context_recall=.9, faithfulness=.9,
                         answer_relevancy=.9, factual_correctness=.9)
    current = MetricSet(context_precision=.8, context_recall=.9, faithfulness=.9,
                        answer_relevancy=.9, factual_correctness=.9)
    _, passed = compare_metrics(current, baseline)
    assert passed is False
