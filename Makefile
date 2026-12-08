.PHONY: help venv install up down logs ps migrate setup api worker test lint fmt typecheck ctx ai-only ai-only-log qdrant-only seed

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
	@echo "ai-only   run ONLY the AI API (no Nest/frontend/DB/docker) with data-flow console trace"
	@echo "ai-only-log  same as ai-only, also saves console to logs/flow.log (search with grep)"
	@echo "qdrant-only  start just the Qdrant container (for QDRANT_URL=http://localhost:6333)"
	@echo "seed      load demo products/FAQ/reviews into a Qdrant server"

venv:
	$(PY) -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e ".[dev,observability]"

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
	.venv/bin/uvicorn ai_service.main:app --reload --port 8100 --app-dir src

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

ai-only:
	.venv/bin/uvicorn ai_service.main:app --reload --port 8100 --app-dir src

ai-only-log:
	mkdir -p logs && .venv/bin/uvicorn ai_service.main:app --reload --port 8100 --app-dir src 2>&1 | tee logs/flow.log

qdrant-only:
	docker compose up -d qdrant

seed:
	.venv/bin/python -m ai_service.cli seed-demo
