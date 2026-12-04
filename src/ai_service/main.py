"""FastAPI app factory and lifespan (startup/shutdown of all clients)."""

from __future__ import annotations

from typing import Any

async def lifespan(app: Any) -> Any:
    """Start Runtime (DB, Redis, Qdrant, LLM, graphs) on boot; close on shutdown."""
    raise NotImplementedError

def create_app() -> Any:
    """Build FastAPI app: middleware, error handlers, routers, lifespan."""
    raise NotImplementedError

app = None  # = create_app()
