from typing import Any

from pydantic import BaseModel, Field


class EvaluationSample(BaseModel):
    question: str
    answer: str
    contexts: list[str] = Field(default_factory=list)
    ground_truth: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class EvaluationRequest(BaseModel):
    samples: list[EvaluationSample]
    prompt_version: str = "v1"
    model_name: str = "gpt-4o-mini"
    run_name: str | None = None
    baseline_run_id: str | None = None


class MetricSet(BaseModel):
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    factual_correctness: float


class LatencyAndCost(BaseModel):
    mean_latency_ms: float
    p95_latency_ms: float
    mean_prompt_tokens: float
    mean_completion_tokens: float


class RegressionResult(BaseModel):
    compared: bool
    baseline_run_id: str | None = None
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    passed: bool = True


class EvaluationResult(BaseModel):
    run_id: str
    prompt_version: str
    model_name: str
    metrics: MetricSet
    operations: LatencyAndCost
    regression: RegressionResult
    ragas_available: bool
    metadata: dict[str, Any] = Field(default_factory=dict)
