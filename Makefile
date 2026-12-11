.PHONY: install dev test run docker

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q

run:
	uvicorn app.main:app --reload --port 8000

docker:
	docker compose up --build
