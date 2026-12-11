# RAG Reliability Platform

A reusable FastAPI service for evaluating the reliability of RAG and LLM applications. It combines RAGAS metrics, deterministic fallback metrics, MLflow run tracking, optional Langfuse/LangSmith tracing, BEIR/Hugging Face datasets, latency, token usage, and prompt/model regression checks.

## Metrics

- **Retrieval quality:** context precision and context recall
- **Groundedness:** faithfulness
- **Generation quality:** answer relevancy
- **Factual correctness:** token-overlap fallback when RAGAS execution is unavailable
- **Operations:** mean/P95 latency and mean prompt/completion tokens
- **Regression:** compares a run against an MLflow baseline with configurable 5-point default thresholds

RAGAS is integrated and prepared for each `SingleTurnSample`. A provider/API-backed RAGAS `evaluate()` pass can be added as your RAGAS/LangChain model configuration evolves.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for interactive API documentation.

## Run an evaluation

```bash
python -m app.evaluation.cli sample_data/evaluation_request.json
```

Or use the API:

```bash
curl -X POST http://localhost:8000/evaluate \
  -H 'content-type: application/json' \
  --data-binary @sample_data/evaluation_request.json
```

## BEIR datasets

```bash
curl 'http://localhost:8000/datasets/beir/fiqa?split=test&limit=10'
```

The Hugging Face dataset may require downloading data and, for gated resources, valid Hugging Face credentials.

## Observability

Set the variables in `.env`:

- `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST`
- LangSmith: `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT`
- `OPENAI_API_KEY` and `OPENAI_MODEL` for LLM-backed evaluations

Start MLflow locally with Docker:

```bash
docker compose up --build
```

Services:

- Evaluation API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

## Testing

```bash
pytest -q
```

## VS Code

The workspace recommends the Python, Pylance, Docker, and Ruff extensions. Claude/agent extensions are intentionally not pinned because marketplace availability varies by account and editor version.
