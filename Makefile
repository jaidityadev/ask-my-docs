.PHONY: install dev ingest serve eval test lint clean docker-up docker-down

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

ingest:
	python -m rag.ingest.pipeline

serve:
	uvicorn rag.api.main:app --reload --host 0.0.0.0 --port 8000

eval:
	python -m rag.evaluation.runner --golden eval/golden_qa.jsonl --output eval/reports/

test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

clean:
	rm -rf __pycache__ .pytest_cache *.egg-info dist build
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

download-papers:
	python scripts/download_papers.py
