"""Mounts all route modules under /v1 and /health."""

from __future__ import annotations

from typing import Any

def build_api_router() -> Any:
    """Return APIRouter including health, chat, threads, feedback, search, ingest."""
    raise NotImplementedError

