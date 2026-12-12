.PHONY: install test test-cov lint typecheck up down logs demo eval clean

VENV := .venv
PYTHON := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy

install:
	uv venv --python 3.12 $(VENV)
	uv pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTEST) tests/unit tests/integration -v

test-cov:
	$(PYTEST) tests/unit tests/integration -v --cov=app --cov=eval --cov-report=term-missing

lint:
	$(RUFF) check app eval tests scripts

typecheck:
	$(MYPY) app eval

up:
	docker compose up -d --build

down:
	docker compose down -v

logs:
	docker compose logs -f api worker

demo:
	$(PYTHON) scripts/run_demo.py --base-url http://localhost:8000

eval:
	$(PYTHON) -m eval.runner --base-url http://localhost:8000 --output-dir reports

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage data/demo_corpus
