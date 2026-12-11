import argparse
import json

from app.main import app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a RAG evaluation JSON file")
    parser.add_argument("input", help="JSON file containing EvaluationRequest-compatible data")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as file:
        payload = json.load(file)

    from fastapi.testclient import TestClient

    response = TestClient(app).post("/evaluate", json=payload)
    print(json.dumps(response.json(), indent=2))
