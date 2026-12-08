"""FastAPI dependencies shared by routes."""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import Request

from ai_service.core.context import RequestContext
from ai_service.core.flow import flow
from ai_service.security.gateway_auth import CTX_HEADER, SIG_HEADER, verify_context
from ai_service.settings import get_settings


def get_rt() -> Any:
    """Return Runtime."""
    from ai_service.runtime import get_runtime

    return get_runtime()


async def get_ctx(request: Request) -> RequestContext:
    """Verify gateway HMAC headers → RequestContext; bind ids to every log line of this request."""
    settings = get_settings()
    if settings.is_local and settings.dev_skip_auth and not request.headers.get(CTX_HEADER):
        # AI-only testing: no Nest gateway to sign headers → use a fake customer. ENV=local only.
        ctx = RequestContext(
            user_id="dev_user", role="customer", vendor_id=None, trace_id="dev-trace",
            exp=9_999_999_999, raw_ctx="", raw_sig="",
        )
        flow("get_ctx DEV_SKIP_AUTH (no gateway headers)", out=ctx, next_="route handler")
        structlog.contextvars.bind_contextvars(user_id=ctx.user_id, role=ctx.role, trace_id=ctx.trace_id)
        return ctx
    ctx = verify_context(
        request.headers.get(CTX_HEADER),
        request.headers.get(SIG_HEADER),
        settings.gateway_hmac_secret.get_secret_value(),
        max_age_s=settings.gateway_ctx_max_age_s,
    )
    structlog.contextvars.bind_contextvars(user_id=ctx.user_id, role=ctx.role, trace_id=ctx.trace_id)
    return ctx


async def get_db_session() -> Any:
    """Yield AsyncSession (request-scoped; NOT used inside SSE generators)."""
    raise NotImplementedError


async def enforce_chat_rate_limit(ctx: Any = None) -> None:
    """Per-user chat rate limit via Redis; raise 429."""
    raise NotImplementedError


def require_role(*roles: str) -> Any:
    """Dependency factory: allow only given roles."""
    raise NotImplementedError
