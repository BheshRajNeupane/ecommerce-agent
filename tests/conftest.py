"""Shared fixtures. Unit tests need no network, Docker or API keys."""

import os
from types import SimpleNamespace
from typing import Any

import pytest

# Settings requires these; set before any ai_service import reads them.
os.environ.setdefault("GATEWAY_HMAC_SECRET", "test-secret-not-for-prod")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")

from ai_service.core.context import RequestContext  # noqa: E402
from ai_service.tools.deps import ToolDeps, set_tool_deps  # noqa: E402


@pytest.fixture
def ctx() -> RequestContext:
    return RequestContext(
        user_id="u_1", role="customer", vendor_id=None, trace_id="t_1",
        exp=9_999_999_999, raw_ctx="raw", raw_sig="sig",
    )


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def aembed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1, 0.2, 0.3]


class FakeQdrant:
    """Mimics AsyncQdrantClient.query_points enough for tool tests."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.calls: list[dict[str, Any]] = []

    async def query_points(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        points = [SimpleNamespace(id=str(i), score=0.9 - i * 0.1, payload=p) for i, p in enumerate(self.payloads)]
        return SimpleNamespace(points=points)


class FakeNest:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    async def get(self, path: str, ctx: Any, params: Any = None) -> Any:
        self.calls.append(("GET", path))
        return self.responses[path]

    async def post(self, path: str, ctx: Any, json: Any = None) -> Any:
        self.calls.append(("POST", path))
        return self.responses[path]


@pytest.fixture
def fake_deps():
    def _make(payloads: list[dict[str, Any]] | None = None, nest: dict[str, Any] | None = None) -> ToolDeps:
        deps = ToolDeps(nest=FakeNest(nest or {}), qdrant=FakeQdrant(payloads or []), embedder=FakeEmbedder())
        set_tool_deps(deps)
        return deps

    return _make
