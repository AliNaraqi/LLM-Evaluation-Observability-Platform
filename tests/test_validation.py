from app.core.schemas import EvaluationSample, StructuralMetrics
from app.evaluation.evaluator import evaluate_samples
from app.evaluation.regression import compare_structural_metrics
from app.evaluation.validation import parse_json_output, validate_structured_output


def test_empty_response_detection():
    result = evaluate_samples([EvaluationSample(question="q", answer="   ")])
    assert result["empty_response_rate"] == 1.0


def test_invalid_json_is_detected():
    parsed = parse_json_output('{"answer":')
    assert not parsed.valid


def test_incomplete_structured_response_validation():
    schema = {
        "type": "object",
        "required": ["answer", "confidence"],
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"},
        },
    }
    result = validate_structured_output('{"answer":"hello"}', schema)
    assert not result.valid


def test_valid_structured_response():
    schema = {
        "type": "object",
        "required": ["answer"],
        "properties": {"answer": {"type": "string"}},
    }
    result = validate_structured_output('{"answer":"hello"}', schema)
    assert result.valid


def test_structural_failure_rates():
    schema = {
        "type": "object",
        "required": ["answer"],
        "properties": {"answer": {"type": "string"}},
    }
    samples = [
        EvaluationSample(question="q1", answer="", finish_reason="stop"),
        EvaluationSample(question="q2", answer="{bad", finish_reason="length"),
        EvaluationSample(question="q3", answer='{"answer":"ok"}', finish_reason="stop"),
        EvaluationSample(question="q4", answer='{"confidence":0.5}', finish_reason="stop"),
    ]
    result = evaluate_samples(samples, schema)
    assert result["empty_response_rate"] == 0.25
    assert result["truncation_rate"] == 0.25
    assert result["parsing_failure_rate"] == 0.25
    assert result["validation_failure_rate"] == 0.25


def test_structural_regression_threshold():
    baseline = StructuralMetrics(
        empty_response_rate=0.0,
        truncation_rate=0.0,
        parsing_failure_rate=0.0,
        validation_failure_rate=0.0,
    )
    current = StructuralMetrics(
        empty_response_rate=0.04,
        truncation_rate=0.03,
        parsing_failure_rate=0.02,
        validation_failure_rate=0.01,
    )
    _, passed = compare_structural_metrics(current, baseline)
    assert passed


def test_structural_regression_fails_for_large_increase():
    baseline = StructuralMetrics(
        empty_response_rate=0.0,
        truncation_rate=0.0,
        parsing_failure_rate=0.0,
        validation_failure_rate=0.0,
    )
    current = StructuralMetrics(
        empty_response_rate=0.1,
        truncation_rate=0.0,
        parsing_failure_rate=0.0,
        validation_failure_rate=0.0,
    )
    _, passed = compare_structural_metrics(current, baseline)
    assert not passed
