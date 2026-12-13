from fastapi import FastAPI, HTTPException

from app.core.config import settings
from app.core.schemas import (
    EvaluationRequest,
    EvaluationResult,
    LatencyAndCost,
    MetricSet,
    RegressionResult,
    StructuralMetrics,
)
from app.datasets.beir import load_beir
from app.evaluation.evaluator import evaluate_samples
from app.evaluation.regression import (
    compare_metrics,
    compare_structural_metrics,
    dataset_versions_compatible,
)
from app.datasets.versioning import (
    DatasetSnapshotStore,
    fingerprint_evaluation_dataset,
    fingerprint_source_documents,
)
from app.evaluation.judges import build_evaluation_judge
from app.observability.tracking import Tracker

app = FastAPI(
    title="RAG Reliability Platform",
    description="Evaluation and regression testing for RAG and LLM applications",
    version="0.1.0",
)
tracker = Tracker(settings)
dataset_snapshots = DatasetSnapshotStore(".dataset_snapshots")


@app.get("/health")
def health():
    return {"status": "ok", "mlflow": tracker.mlflow is not None, "langfuse": tracker.langfuse is not None}


@app.post("/evaluate", response_model=EvaluationResult)
def evaluate(request: EvaluationRequest):
    if not request.samples:
        raise HTTPException(status_code=422, detail="At least one evaluation sample is required")

    tracker.start_run(request.run_name)
    judge = build_evaluation_judge(
        settings.evaluation_judge_provider,
        settings.evaluation_judge_model,
        settings.evaluation_judge_api_key or settings.openai_api_key,
    )
    raw = evaluate_samples(request.samples, request.output_schema, judge.llm if judge.available else None)
    metrics = MetricSet(
        context_precision=raw["context_precision"],
        context_recall=raw["context_recall"],
        faithfulness=raw["faithfulness"],
        answer_relevancy=raw["answer_relevancy"],
        factual_correctness=raw["factual_correctness"],
        hallucination_score=raw["hallucination_score"],
    )
    structural = StructuralMetrics(
        empty_response_rate=raw["empty_response_rate"],
        truncation_rate=raw["truncation_rate"],
        parsing_failure_rate=raw["parsing_failure_rate"],
        validation_failure_rate=raw["validation_failure_rate"],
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
    } | structural.model_dump()
    dataset_fingerprint = fingerprint_evaluation_dataset(request.samples)
    source_documents = {
        f"sample-{index}/context-{context_index}": context
        for index, sample in enumerate(request.samples)
        for context_index, context in enumerate(sample.contexts)
    }
    corpus_fingerprint = fingerprint_source_documents(source_documents)
    dataset_snapshots.store_snapshot(
        request.dataset_id,
        request.dataset_version,
        request.corpus_version,
        request.samples,
        corpus_fingerprint=corpus_fingerprint,
        source_documents=source_documents,
    )

    dataset_params = {
        "prompt_version": request.prompt_version,
        "model_name": request.model_name,
        "dataset_id": request.dataset_id,
        "dataset_version": request.dataset_version,
        "corpus_version": request.corpus_version,
    }
    dataset_tags = {
        "prompt_version": request.prompt_version,
        "model_name": request.model_name,
        "dataset_fingerprint": dataset_fingerprint,
        "corpus_fingerprint": corpus_fingerprint,
    }
    run_id = tracker.log(dataset_params, mlflow_metrics, dataset_tags)
    tracker.log_structural_metrics(structural.model_dump())
    tracker.log_dataset_version(
        request.dataset_id,
        request.dataset_version,
        request.corpus_version,
        dataset_fingerprint,
        corpus_fingerprint,
    )

    regression = RegressionResult(compared=False, baseline_run_id=request.baseline_run_id)
    if request.baseline_run_id:
        baseline_metrics = tracker.get_run_metrics(request.baseline_run_id)
        required = set(MetricSet.model_fields)
        if required.issubset(baseline_metrics):
            baseline_metadata = tracker.get_run_metadata(request.baseline_run_id)
            current_metadata = {
                "dataset_id": request.dataset_id,
                "dataset_version": request.dataset_version,
                "corpus_version": request.corpus_version,
                "dataset_fingerprint": dataset_fingerprint,
                "corpus_fingerprint": corpus_fingerprint,
            }
            compatible, incompatible_reason = dataset_versions_compatible(
                current_metadata, baseline_metadata
            )
            if compatible:
                baseline = MetricSet(**{name: baseline_metrics[name] for name in required})
                deltas, passed = compare_metrics(metrics, baseline)
                structural_fields = set(StructuralMetrics.model_fields)
                if structural_fields.issubset(baseline_metrics):
                    baseline_structural = StructuralMetrics(
                        **{name: baseline_metrics[name] for name in structural_fields}
                    )
                    structural_deltas, structural_passed = compare_structural_metrics(
                        structural, baseline_structural
                    )
                    deltas.update(structural_deltas)
                    passed = passed and structural_passed
                regression = RegressionResult(
                    compared=True,
                    baseline_run_id=request.baseline_run_id,
                    metric_deltas=deltas,
                    passed=passed,
                )
            else:
                regression = RegressionResult(
                    compared=False,
                    baseline_run_id=request.baseline_run_id,
                    passed=False,
                    incompatible_reason=incompatible_reason,
                )
    tracker.end_run()
    tracker.flush()

    return EvaluationResult(
        run_id=run_id,
        prompt_version=request.prompt_version,
        model_name=request.model_name,
        dataset_id=request.dataset_id,
        dataset_version=request.dataset_version,
        corpus_version=request.corpus_version,
        metrics=metrics,
        operations=operations,
        structural=structural,
        regression=regression,
        ragas_available=raw["ragas_available"],
        metadata={
            "ragas_samples_prepared": raw["ragas_samples_prepared"],
            "finish_reasons": {
                reason: sum(
                    1 for sample in request.samples
                    if (sample.finish_reason or "unknown") == reason
                )
                for reason in sorted({sample.finish_reason or "unknown" for sample in request.samples})
            },
        },
    )


@app.get("/datasets/beir/{name}")
def beir_preview(name: str, split: str = "test", limit: int = 10):
    try:
        return {"name": name, "split": split, "records": load_beir(name, split, limit)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Unable to load BEIR dataset: {exc}") from exc
