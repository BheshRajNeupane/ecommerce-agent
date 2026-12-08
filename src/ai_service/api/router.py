"""Mounts all route modules under /v1 and /health."""

from __future__ import annotations

from fastapi import APIRouter

from ai_service.api.routes import agent, health, rag, search, shopping_list


def build_api_router() -> APIRouter:
    """Routers that work in AI-only mode.

    Not mounted yet (skeleton, need Postgres/Redis/LangGraph): chat, threads, feedback, ingest.
    """
    router = APIRouter()
    router.include_router(health.router)
    router.include_router(search.router)
    router.include_router(rag.router)
    router.include_router(shopping_list.router)
    router.include_router(agent.router)
    return router
