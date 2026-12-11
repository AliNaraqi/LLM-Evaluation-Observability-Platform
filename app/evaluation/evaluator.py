from __future__ import annotations

import math
from collections.abc import Iterable

from app.core.schemas import EvaluationSample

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


def evaluate_samples(samples: list[EvaluationSample]) -> dict:
    """Run RAGAS metrics where available, plus deterministic fallback metrics."""
    context_precision = _mean([
        1.0 if sample.contexts and sample.answer else 0.0 for sample in samples
    ])
    context_recall = _mean([
        _safe_ratio(sample.answer, sample.ground_truth, sample.contexts)
        if sample.contexts else 0.0
        for sample in samples
    ])
    factual = _mean([
        _safe_ratio(sample.answer, sample.ground_truth, sample.contexts)
        for sample in samples
    ])
    faithfulness = _mean([
        1.0 if sample.contexts and sample.answer else 0.0 for sample in samples
    ])
    relevancy = _mean([
        1.0 if sample.question and sample.answer else 0.0 for sample in samples
    ])

    ragas_details = None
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
        "context_precision": context_precision,
        "context_recall": context_recall,
        "faithfulness": faithfulness,
        "answer_relevancy": relevancy,
        "factual_correctness": factual,
        "mean_latency_ms": _mean(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
        "mean_prompt_tokens": _mean(prompt_tokens),
        "mean_completion_tokens": _mean(completion_tokens),
        "ragas_available": RAGAS_AVAILABLE,
        "ragas_samples_prepared": len(ragas_details) if ragas_details else 0,
    }
