"""Standard trace metadata + score names. One schema for every trace, so dashboards and
filters work the same across features.

Where each field ends up in Langfuse:
    user_id, session_id      → first-class trace fields (cost/usage per user & session)
    environment              → first-class (set once on the client: local / staging / production)
    app_version              → trace "version" (compare releases)
    tags                     → feature + role (cheap filters in the UI)
    everything else          → trace metadata (string values, ≤200 chars each)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from ai_service import __version__

APPLICATION = "ai-service"
API_VERSION = "v1"
TRACE_HEADER = "X-Trace-Id"  # response header carrying the Langfuse trace id

if TYPE_CHECKING:
    from ai_service.core.context import RequestContext


@dataclass(frozen=True, slots=True)
class TraceMetadata:
    """Identifiers attached to every observation of one request.

    Never put secrets or raw PII here: these values are propagated to every child span.
    """

    feature: str  # "search", "shopping_list", "chat", ...
    endpoint: str | None = None  # "POST /v1/search"
    user_id: str | None = None  # internal id, never email/phone
    session_id: str | None = None  # chat thread id, etc.
    request_id: str | None = None  # gateway trace id → correlate with logs and Nest
    tenant_id: str | None = None  # vendor_id for vendor-scoped calls
    role: str | None = None
    app_version: str = __version__
    api_version: str = API_VERSION
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_ctx(
        cls, ctx: RequestContext, *, feature: str, endpoint: str, session_id: str | None = None
    ) -> TraceMetadata:
        """Build from the verified gateway identity (never from request bodies or model output)."""
        return cls(
            feature=feature,
            endpoint=endpoint,
            user_id=ctx.user_id,
            session_id=session_id,
            request_id=ctx.trace_id,
            tenant_id=ctx.vendor_id,
            role=ctx.role,
        )

    def tags(self) -> list[str]:
        return [t for t in (self.feature, self.role) if t]

    def as_metadata(self) -> dict[str, str]:
        """Trace metadata. Langfuse limits each propagated value to 200 chars."""
        meta = {
            "application": APPLICATION,
            "api_version": self.api_version,
            "feature": self.feature,
            "endpoint": self.endpoint,
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            **self.extra,
        }
        return {k: str(v)[:200] for k, v in meta.items() if v is not None}


class ScoreName(StrEnum):
    """Score names used across the app. Fixed names = comparable trends in dashboards."""

    USER_FEEDBACK = "user_feedback"  # 1 = 👍, 0 = 👎 (from the app)
    SEARCH_ZERO_RESULTS = "search_zero_results"  # 1 = relaxed fallback was needed
    ANSWER_RELEVANCE = "answer_relevance"  # LLM-as-judge (configure in Langfuse UI)
    FAITHFULNESS = "faithfulness"  # LLM-as-judge for RAG answers
