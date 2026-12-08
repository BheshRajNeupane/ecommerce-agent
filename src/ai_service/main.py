"""FastAPI app factory and lifespan (startup/shutdown of all clients).

Run:  make api   (or: .venv/bin/uvicorn ai_service.main:app --reload --port 8100 --app-dir src)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ai_service.api.middleware import request_id_middleware, timing_middleware
from ai_service.api.router import build_api_router
from ai_service.core.errors import install_error_handlers
from ai_service.core.flow import banner
from ai_service.core.logging import configure_logging
from ai_service.runtime import Runtime, set_runtime
from ai_service.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start Runtime (Qdrant, embedder, reranker, Nest client) on boot; close on shutdown."""
    settings = get_settings()
    banner("STARTUP ai-service")
    rt = await Runtime.start(settings)
    set_runtime(rt)
    app.state.rt = rt
    try:
        yield
    finally:
        await rt.close()
        set_runtime(None)


def create_app() -> FastAPI:
    """Build FastAPI app: middleware, error handlers, routers, lifespan."""
    settings = get_settings()
    configure_logging(settings)
    app = FastAPI(title="ai-service", version="0.1.0", lifespan=lifespan)
    # added last = runs first: request id banner wraps timing
    app.middleware("http")(timing_middleware)
    app.middleware("http")(request_id_middleware)
    install_error_handlers(app)
    app.include_router(build_api_router())
    return app


app = create_app()
