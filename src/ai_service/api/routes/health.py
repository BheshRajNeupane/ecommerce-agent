"""Liveness/readiness probes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ai_service.api.deps import get_rt

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    """GET /health/live — process up."""
    return {"status": "ok"}


@router.get("/ready")
async def ready() -> dict[str, Any]:
    """GET /health/ready — Qdrant, embedder reachable; Anthropic key present."""
    checks = await get_rt().health()
    return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}
