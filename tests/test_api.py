from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_evaluate():
    payload = {
        "prompt_version": "test-v1",
        "model_name": "test-model",
        "samples": [{
            "question": "What is RAG?",
            "answer": "Retrieval augmented generation.",
            "contexts": ["RAG combines retrieval and generation."],
            "ground_truth": "Retrieval augmented generation",
            "latency_ms": 100,
            "prompt_tokens": 50,
            "completion_tokens": 10,
        }],
    }
    response = client.post("/evaluate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prompt_version"] == "test-v1"
    assert set(body["metrics"]) == {
        "context_precision", "context_recall", "faithfulness",
        "answer_relevancy", "factual_correctness", "hallucination_score",
    }


def test_empty_evaluation_is_rejected():
    response = client.post("/evaluate", json={"samples": []})
    assert response.status_code == 422
