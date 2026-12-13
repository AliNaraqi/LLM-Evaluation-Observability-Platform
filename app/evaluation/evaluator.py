from __future__ import annotations

import math
from collections.abc import Iterable

from app.core.schemas import EvaluationSample
from app.evaluation.validation import parse_json_output, validate_against_schema
from app.evaluation.semantic import (
    answer_relevancy,
    context_precision,
    context_recall,
    factual_overlap,
    faithfulness,
    hallucination_score,
)

try:
    from ragas.dataset_schema import SingleTurnSample

    RAGAS_AVAILABLE = True
except Exception:
    RAGAS_AVAILABLE = False


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _safe_ratio(answer: str, reference: str | None, contexts: list[str]) -> float:
    if not reference:
        return 0.0
    answer_tokens = {token.lower() for token in answer.split() if token.isalpha()}
    ref_tokens = {token.lower() for token in reference.split() if token.isalpha()}
    if not answer_tokens or not ref_tokens:
        return 0.0
    return len(answer_tokens & ref_tokens) / len(ref_tokens)


def execute_ragas_metrics(samples: list[EvaluationSample], judge: Any = None) -> dict[str, float] | None:
    """Execute RAGAS metrics when RAGAS and an evaluation judge are available."""
    if not samples:
        return None
    try:
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy as ragas_answer_relevancy,
            context_precision as ragas_context_precision,
            context_recall as ragas_context_recall,
            faithfulness as ragas_faithfulness,
        )

        try:
            from ragas.dataset_schema import EvaluationDataset

            dataset = EvaluationDataset.from_dict({
                "question": [sample.question for sample in samples],
                "answer": [sample.answer for sample in samples],
                "contexts": [sample.contexts for sample in samples],
                "ground_truth": [sample.ground_truth or "" for sample in samples],
            })
        except Exception:
            from datasets import Dataset

            dataset = Dataset.from_dict({
                "question": [sample.question for sample in samples],
                "answer": [sample.answer for sample in samples],
                "contexts": [sample.contexts for sample in samples],
                "reference": [sample.ground_truth or "" for sample in samples],
            })

        kwargs: dict[str, Any] = {}
        if judge is not None:
            kwargs["llm"] = judge
        result = evaluate(
            dataset=dataset,
            metrics=[
                ragas_context_precision,
                ragas_context_recall,
                ragas_faithfulness,
                ragas_answer_relevancy,
            ],
            **kwargs,
        )
        data = getattr(result, "to_pandas", lambda: None)()
        if data is not None:
            return {str(column): float(data[column].mean()) for column in data.columns if str(column) in {
                "context_precision", "context_recall", "faithfulness", "answer_relevancy"
            }}
        return {
            key: float(value)
            for key, value in dict(result).items()
            if key in {"context_precision", "context_recall", "faithfulness", "answer_relevancy"}
        }
    except Exception:
        return None


def evaluate_samples(
    samples: list[EvaluationSample],
    output_schema: dict | None = None,
    judge: Any = None,
) -> dict:
    """Run RAGAS metrics where available, plus deterministic fallback metrics."""
    context_precision_score = _mean([
        context_precision(sample.contexts, sample.ground_truth) for sample in samples
    ])
    context_recall_score = _mean([
        context_recall(sample.contexts, sample.ground_truth) for sample in samples
    ])
    factual = _mean([
        factual_overlap(sample.answer, sample.ground_truth) for sample in samples
    ])
    faithfulness_score = _mean([
        faithfulness(sample.answer, sample.contexts) for sample in samples
    ])
    relevancy = _mean([
        answer_relevancy(sample.question, sample.answer, sample.contexts) for sample in samples
    ])
    hallucination = _mean([
        hallucination_score(sample.answer, sample.contexts) for sample in samples
    ])

    ragas_details = None
    ragas_metrics = execute_ragas_metrics(samples, judge)
    if ragas_metrics:
        context_precision_score = ragas_metrics.get("context_precision", context_precision_score)
        context_recall_score = ragas_metrics.get("context_recall", context_recall_score)
        faithfulness_score = ragas_metrics.get("faithfulness", faithfulness_score)
        relevancy = ragas_metrics.get("answer_relevancy", relevancy)

    if RAGAS_AVAILABLE and samples:
        try:
            ragas_details = []
            for sample in samples:
                ragas_details.append(SingleTurnSample(
                    user_input=sample.question,
                    response=sample.answer,
                    retrieved_contexts=sample.contexts,
                    reference=sample.ground_truth,
                ))
        except Exception:
            ragas_details = None

    empty_count = sum(1 for sample in samples if not sample.answer or not sample.answer.strip())
    truncation_count = sum(
        1
        for sample in samples
        if (sample.finish_reason or "").lower() in {"length", "max_tokens", "token_limit"}
    )

    parsing_failures = 0
    validation_failures = 0
    structured_candidates = 0
    for sample in samples:
        schema = sample.expected_schema or output_schema
        answer = sample.answer or ""
        if not answer.strip():
            continue
        json_candidate = bool(answer.strip().startswith(("{", "[")))
        if schema is None and not json_candidate:
            continue
        structured_candidates += 1
        parsed = parse_json_output(answer)
        if not parsed.valid:
            parsing_failures += 1
            continue
        if schema is not None:
            validated = validate_against_schema(parsed.parsed, schema)
            if not validated.valid:
                validation_failures += 1

    def rate(count: int) -> float:
        return count / len(samples) if samples else 0.0

    latencies = [s.latency_ms for s in samples if s.latency_ms is not None]
    prompt_tokens = [s.prompt_tokens for s in samples if s.prompt_tokens is not None]
    completion_tokens = [s.completion_tokens for s in samples if s.completion_tokens is not None]

    def percentile(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, math.ceil(pct * len(ordered) - 1))
        return ordered[index]

    return {
        "context_precision": context_precision_score,
        "context_recall": context_recall_score,
        "faithfulness": faithfulness_score,
        "answer_relevancy": relevancy,
        "factual_correctness": factual,
        "mean_latency_ms": _mean(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
        "mean_prompt_tokens": _mean(prompt_tokens),
        "mean_completion_tokens": _mean(completion_tokens),
        "ragas_available": RAGAS_AVAILABLE,
        "ragas_samples_prepared": len(ragas_details) if ragas_details else 0,
        "empty_response_rate": rate(empty_count),
        "truncation_rate": rate(truncation_count),
        "parsing_failure_rate": rate(parsing_failures),
        "validation_failure_rate": rate(validation_failures),
        "hallucination_score": hallucination,
    }
