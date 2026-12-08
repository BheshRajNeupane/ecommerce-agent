"""HTTP client for Nest's /internal-ai/* endpoints.

- Forwards the gateway's signed context headers unchanged → Nest checks the same identity
  and applies its own permission rules (the AI service never bypasses them).
- Short timeout: a slow Nest call must not freeze the chat.
- Errors are typed so tools can turn them into short messages for the model.
"""

from typing import Any

import httpx

from ai_service.core.context import RequestContext
from ai_service.core.flow import flow
from ai_service.security.gateway_auth import CTX_HEADER, SIG_HEADER


class NestError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class NestNotFound(NestError): ...


class NestForbidden(NestError): ...


class NestUnavailable(NestError): ...


class NestClient:
    def __init__(self, base_url: str, timeout_s: float = 3.0, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s, connect=1.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    @staticmethod
    def _headers(ctx: RequestContext) -> dict[str, str]:
        return {CTX_HEADER: ctx.raw_ctx, SIG_HEADER: ctx.raw_sig, "X-Trace-Id": ctx.trace_id}

    async def _request(self, method: str, path: str, ctx: RequestContext, **kwargs: Any) -> Any:
        flow(f"Nest {method} {path}", inp=kwargs.get("params") or kwargs.get("json"),
             next_="Nest backend /internal-ai/* (HTTP)")
        try:
            resp = await self._client.request(method, path, headers=self._headers(ctx), **kwargs)
        except httpx.TimeoutException as exc:
            flow(f"Nest {method} {path}", error="timeout", next_="caller fallback")
            raise NestUnavailable("Nest timed out") from exc
        except httpx.HTTPError as exc:
            flow(f"Nest {method} {path}", error=exc, next_="caller fallback")
            raise NestUnavailable(f"Nest unreachable: {type(exc).__name__}") from exc

        if resp.status_code == 404:
            raise NestNotFound("Not found", 404)
        if resp.status_code in (401, 403):
            raise NestForbidden("Not allowed", resp.status_code)
        if resp.status_code >= 500:
            raise NestUnavailable("Nest error", resp.status_code)
        if resp.status_code >= 400:
            raise NestError(resp.text[:200], resp.status_code)
        data = resp.json() if resp.content else None
        flow(f"Nest {method} {path} → {resp.status_code}", out=data, next_="caller")
        return data

    async def get(self, path: str, ctx: RequestContext, params: dict[str, Any] | None = None) -> Any:
        return await self._request("GET", path, ctx, params=params)

    async def post(self, path: str, ctx: RequestContext, json: dict[str, Any] | None = None) -> Any:
        return await self._request("POST", path, ctx, json=json)

    async def close(self) -> None:
        await self._client.aclose()
