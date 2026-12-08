"""HTTP middleware."""

from __future__ import annotations

import time
import uuid
from typing import Any

import structlog

from ai_service.core.flow import banner, end_request


async def request_id_middleware(request: Any, call_next: Any) -> Any:
    """Attach trace/request id to logs and response header; print a banner per request."""
    request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    banner(f"{request.method} {request.url.path}  (id {request_id})")
    response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    return response


async def timing_middleware(request: Any, call_next: Any) -> Any:
    """Print latency + status per request."""
    start = time.monotonic()
    response = await call_next(request)
    ms = int((time.monotonic() - start) * 1000)
    response.headers["X-Response-Time-ms"] = str(ms)
    end_request(response.status_code, ms)
    return response
