from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", (text or "").lower())


def _ngrams(tokens: list[str], size: int) -> Counter:
    return Counter(tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1))


def overlap_score(left: str, right: str, ngram: int = 1) -> float:
    left_ngrams = _ngrams(_tokens(left), ngram)
    right_ngrams = _ngrams(_tokens(right), ngram)
    if not left_ngrams or not right_ngrams:
        return 0.0
    overlap = sum((left_ngrams & right_ngrams).values())
    total = sum(left_ngrams.values())
    return overlap / total if total else 0.0


def answer_relevancy(question: str, answer: str, contexts: Iterable[str] = ()) -> float:
    if not answer or not answer.strip():
        return 0.0
    question_tokens = set(_tokens(question))
    answer_tokens = set(_tokens(answer))
    context_tokens = set(_tokens(" ".join(contexts)))
    if not answer_tokens:
        return 0.0
    question_overlap = len(question_tokens & answer_tokens) / len(question_tokens) if question_tokens else 0.0
    context_overlap = len(context_tokens & answer_tokens) / len(answer_tokens) if context_tokens else 0.0
    return round(min(1.0, 0.65 * question_overlap + 0.35 * context_overlap), 6)


def faithfulness(answer: str, contexts: Iterable[str]) -> float:
    context = " ".join(contexts)
    if not answer or not answer.strip():
        return 0.0
    if not context or not context.strip():
        return 0.0

    answer_tokens = _tokens(answer)
    context_tokens = set(_tokens(context))
    if not answer_tokens:
        return 0.0
    supported = sum(token in context_tokens for token in answer_tokens)
    unigram_support = supported / len(answer_tokens)
    bigram_support = overlap_score(answer, context, 2)
    return round(min(1.0, 0.65 * unigram_support + 0.35 * bigram_support), 6)


def hallucination_score(answer: str, contexts: Iterable[str]) -> float:
    return round(1.0 - faithfulness(answer, contexts), 6)


def context_precision(contexts: Iterable[str], ground_truth: str | None) -> float:
    contexts = list(contexts)
    if not contexts:
        return 0.0
    if not ground_truth:
        return 0.0
    relevant = [overlap_score(context, ground_truth) for context in contexts]
    if not relevant:
        return 0.0
    precision_sum = 0.0
    relevant_seen = 0
    for rank, score in enumerate(relevant, start=1):
        if score >= 0.20:
            relevant_seen += 1
            precision_sum += relevant_seen / rank
    return round(precision_sum / len(contexts), 6)


def context_recall(contexts: Iterable[str], ground_truth: str | None) -> float:
    if not ground_truth:
        return 0.0
    combined = " ".join(contexts)
    if not combined:
        return 0.0
    reference_ngrams = _ngrams(_tokens(ground_truth), 1)
    context_ngrams = _ngrams(_tokens(combined), 1)
    if not reference_ngrams:
        return 0.0
    covered = sum((reference_ngrams & context_ngrams).values())
    return round(min(1.0, covered / sum(reference_ngrams.values())), 6)


def factual_overlap(answer: str, ground_truth: str | None) -> float:
    if not answer or not ground_truth:
        return 0.0
    unigram = overlap_score(answer, ground_truth, 1)
    bigram = overlap_score(answer, ground_truth, 2)
    return round(min(1.0, 0.7 * unigram + 0.3 * bigram), 6)
