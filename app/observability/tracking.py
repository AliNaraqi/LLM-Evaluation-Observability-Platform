from __future__ import annotations

from typing import Any


class Tracker:
    def __init__(self, settings):
        self.settings = settings
        self.mlflow = None
        self.langfuse = None

        if settings.mlflow_tracking_uri:
            try:
                import mlflow

                mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
                mlflow.set_experiment(settings.mlflow_experiment)
                self.mlflow = mlflow
            except Exception:
                pass

        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self.langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception:
                pass

    def start_run(self, run_name: str | None = None):
        if self.mlflow:
            return self.mlflow.start_run(run_name=run_name)
        return None

    def log(self, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str]) -> str:
        if self.mlflow:
            self.mlflow.log_params(params)
            self.mlflow.log_metrics(metrics)
            self.mlflow.set_tags(tags)
            active = self.mlflow.active_run()
            return active.info.run_id if active else "local-" + str(id(metrics))
        return "local-" + str(id(metrics))

    def log_dataset_version(
        self,
        dataset_id: str,
        dataset_version: str,
        corpus_version: str,
        dataset_fingerprint: str,
        corpus_fingerprint: str,
    ) -> None:
        params = {
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "corpus_version": corpus_version,
        }
        tags = {
            "dataset_fingerprint": dataset_fingerprint,
            "corpus_fingerprint": corpus_fingerprint,
        }
        if self.mlflow:
            self.mlflow.log_params(params)
            self.mlflow.set_tags(tags)

    def log_structural_metrics(self, structural_metrics: dict[str, float]) -> None:
        if self.mlflow:
            self.mlflow.log_metrics(structural_metrics)

    def get_run_metrics(self, run_id: str) -> dict[str, float]:
        if not self.mlflow:
            return {}
        try:
            run = self.mlflow.tracking.MlflowClient().get_run(run_id)
            return dict(run.data.metrics)
        except Exception:
            return {}

    def get_run_metadata(self, run_id: str) -> dict[str, str]:
        if not self.mlflow:
            return {}
        try:
            run = self.mlflow.tracking.MlflowClient().get_run(run_id)
            return {**dict(run.data.params), **dict(run.data.tags)}
        except Exception:
            return {}

    def end_run(self):
        if self.mlflow:
            self.mlflow.end_run()

    def flush(self):
        if self.langfuse:
            try:
                self.langfuse.flush()
            except Exception:
                pass
