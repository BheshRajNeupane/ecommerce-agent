"""HTTP middleware."""

from __future__ import annotations

from typing import Any

async def request_id_middleware(request: Any, call_next: Any) -> Any:
    """Attach trace/request id to logs and response header."""
    raise NotImplementedError

async def timing_middleware(request: Any, call_next: Any) -> Any:
    """Record latency metric per route."""
    raise NotImplementedError

