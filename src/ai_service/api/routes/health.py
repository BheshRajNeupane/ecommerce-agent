"""Liveness/readiness probes."""

from __future__ import annotations

from typing import Any

async def live() -> dict[str, str]:
    """GET /health/live — process up."""
    raise NotImplementedError

async def ready() -> dict[str, Any]:
    """GET /health/ready — DB, Redis, Qdrant, embedder reachable."""
    raise NotImplementedError

