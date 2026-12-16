.PHONY: eval eval-fast eval-baseline eval-ragas eval-compare langfuse-env langfuse-up langfuse-down langfuse-logs help venv install up down logs ps migrate setup api worker test lint fmt typecheck ctx

PY ?= python3.12

help:
	@echo "venv      create .venv with Python 3.12 and install deps"
	@echo "up        start the full stack (postgres, redis, qdrant, embeddings, migrate, api, worker)"
	@echo "down      stop the stack"
	@echo "logs      follow api + worker logs"
	@echo "migrate   run alembic migrations (local venv)"
	@echo "setup     create LangGraph tables + Qdrant collections (local venv)"
	@echo "api       run the API locally with reload"
	@echo "worker    run the BullMQ worker locally"
	@echo "test      run unit tests"
	@echo "lint      ruff check"
	@echo "ctx       print signed gateway headers for curl testing"
	@echo "eval           run all evals (LLM suites need ANTHROPIC_API_KEY); exit 1 on regression"
	@echo "eval-fast      deterministic evals only (no LLM, free)"
	@echo "eval-baseline  run all evals and save scores as the new baseline"
	@echo "eval-ragas     RAGAS suite only (faithfulness, relevancy, factual correctness, context P/R)"
	@echo "eval-compare   latest run vs. baseline (or: make eval-compare RUNS=\"<before> <after>\")"
	@echo "langfuse-env   generate self-hosted Langfuse secrets + keys (once)"
	@echo "langfuse-up    start self-hosted Langfuse (http://localhost:9050)"
	@echo "langfuse-down  stop Langfuse (data kept)"

venv:
	$(PY) -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e ".[dev,observability,eval]"

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f ai-api ai-worker

ps:
	docker compose ps

migrate:
	.venv/bin/alembic upgrade head

setup:
	.venv/bin/python -m ai_service.cli setup

api:
	.venv/bin/uvicorn ai_service.main:app --reload --port 9020 --app-dir src

worker:
	.venv/bin/python -m ai_service.workers.main

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests

fmt:
	.venv/bin/ruff format src tests && .venv/bin/ruff check --fix src tests

typecheck:
	.venv/bin/mypy src

ctx:
	.venv/bin/python scripts/sign_ctx.py --user-id u_123 --role customer

# --- Self-hosted Langfuse (tracing) ---
LANGFUSE_COMPOSE = docker compose -p ai_ecom_langfuse -f docker-compose.langfuse.yml --env-file .env.langfuse

langfuse-env:
	./scripts/langfuse_env.sh

langfuse-up:
	@test -f .env.langfuse || ./scripts/langfuse_env.sh
	$(LANGFUSE_COMPOSE) up -d
	@echo "Langfuse starting: http://localhost:9050 (first boot runs migrations, ~1-2 min)"

langfuse-down:
	$(LANGFUSE_COMPOSE) down

langfuse-logs:
	$(LANGFUSE_COMPOSE) logs -f langfuse-web langfuse-worker

# --- Evals (see evals/README.md) ---
EVAL = PYTHONPATH=src:. .venv/bin/python -m evals.run_eval

eval:
	$(EVAL) $(ARGS)

eval-fast:
	$(EVAL) --no-llm $(ARGS)

eval-baseline:
	$(EVAL) --update-baseline $(ARGS)

eval-ragas:
	$(EVAL) --suite ragas_rag $(ARGS)

eval-compare:
	PYTHONPATH=src:. .venv/bin/python -m evals.compare $(RUNS)
