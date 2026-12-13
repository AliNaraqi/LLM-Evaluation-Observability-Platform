from app.core.schemas import EvaluationSample
from app.evaluation.benchmark import benchmark_against_human_labels
from app.evaluation.evaluator import evaluate_samples
from app.evaluation.judges import build_evaluation_judge
from app.evaluation.semantic import context_precision, context_recall, faithfulness, hallucination_score


def test_semantic_faithfulness_and_hallucination():
    answer = "Paris is the capital of France"
    contexts = ["France has a capital city named Paris"]
    score = faithfulness(answer, contexts)
    assert 0.0 < score <= 1.0
    assert hallucination_score(answer, contexts) == round(1.0 - score, 6)


def test_empty_answer_has_no_hallucination_support():
    assert faithfulness("", ["Paris is in France"]) == 0.0


def test_context_precision_and_recall_use_reference():
    relevant = "Paris is the capital and largest city of France"
    contexts = [relevant, "The weather in June is warm"]
    precision = context_precision(contexts, relevant)
    recall = context_recall(contexts, relevant)
    assert precision > 0.0
    assert recall > 0.0


def test_evaluator_replaces_presence_fallback():
    sample = EvaluationSample(
        question="What is the capital of France?",
        answer="Berlin",
        contexts=["Paris is the capital of France"],
        ground_truth="Paris is the capital of France",
    )
    result = evaluate_samples([sample])
    assert result["faithfulness"] < 1.0
    assert result["answer_relevancy"] < 1.0
    assert result["context_precision"] > 0.0


def test_judge_supports_multiple_provider_names():
    assert build_evaluation_judge("openai", "gpt-4o-mini").provider == "openai"
    assert build_evaluation_judge("anthropic", "claude-test").provider == "anthropic"
    assert build_evaluation_judge("gemini", "gemini-test").provider == "gemini"


def test_human_label_benchmark():
    report = benchmark_against_human_labels(
        {"faithfulness": [0.9, 0.8, 0.7]},
        {"faithfulness": [0.85, 0.75, 0.65]},
    )
    assert report["faithfulness"]["mae"] == 0.05
    assert report["faithfulness"]["correlation"] == 1.0
