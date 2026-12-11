from fastapi import FastAPI, HTTPException

from app.core.config import settings
from app.core.schemas import (
    EvaluationRequest,
    EvaluationResult,
    LatencyAndCost,
    MetricSet,
    RegressionResult,
)
from app.datasets.beir import load_beir
from app.evaluation.evaluator import evaluate_samples
from app.evaluation.regression import compare_metrics
from app.observability.tracking import Tracker

app = FastAPI(
    title="RAG Reliability Platform",
    description="Evaluation and regression testing for RAG and LLM applications",
    version="0.1.0",
)
tracker = Tracker(settings)


@app.get("/health")
def health():
    return {"status": "ok", "mlflow": tracker.mlflow is not None, "langfuse": tracker.langfuse is not None}


@app.post("/evaluate", response_model=EvaluationResult)
def evaluate(request: EvaluationRequest):
    if not request.samples:
        raise HTTPException(status_code=422, detail="At least one evaluation sample is required")

    tracker.start_run(request.run_name)
    raw = evaluate_samples(request.samples)
    metrics = MetricSet(
        context_precision=raw["context_precision"],
        context_recall=raw["context_recall"],
        faithfulness=raw["faithfulness"],
        answer_relevancy=raw["answer_relevancy"],
        factual_correctness=raw["factual_correctness"],
    )
    operations = LatencyAndCost(
        mean_latency_ms=raw["mean_latency_ms"],
        p95_latency_ms=raw["p95_latency_ms"],
        mean_prompt_tokens=raw["mean_prompt_tokens"],
        mean_completion_tokens=raw["mean_completion_tokens"],
    )

    mlflow_metrics = metrics.model_dump() | {
        "mean_latency_ms": operations.mean_latency_ms,
        "p95_latency_ms": operations.p95_latency_ms,
        "mean_prompt_tokens": operations.mean_prompt_tokens,
        "mean_completion_tokens": operations.mean_completion_tokens,
    }
    run_id = tracker.log(
        {"prompt_version": request.prompt_version, "model_name": request.model_name},
        mlflow_metrics,
        {"prompt_version": request.prompt_version, "model_name": request.model_name},
    )

    regression = RegressionResult(compared=False, baseline_run_id=request.baseline_run_id)
    if request.baseline_run_id:
        baseline_metrics = tracker.get_run_metrics(request.baseline_run_id)
        required = set(MetricSet.model_fields)
        if required.issubset(baseline_metrics):
            baseline = MetricSet(**{name: baseline_metrics[name] for name in required})
            deltas, passed = compare_metrics(metrics, baseline)
            regression = RegressionResult(
                compared=True,
                baseline_run_id=request.baseline_run_id,
                metric_deltas=deltas,
                passed=passed,
            )
    tracker.end_run()
    tracker.flush()

    return EvaluationResult(
        run_id=run_id,
        prompt_version=request.prompt_version,
        model_name=request.model_name,
        metrics=metrics,
        operations=operations,
        regression=regression,
        ragas_available=raw["ragas_available"],
        metadata={"ragas_samples_prepared": raw["ragas_samples_prepared"]},
    )


@app.get("/datasets/beir/{name}")
def beir_preview(name: str, split: str = "test", limit: int = 10):
    try:
        return {"name": name, "split": split, "records": load_beir(name, split, limit)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Unable to load BEIR dataset: {exc}") from exc
