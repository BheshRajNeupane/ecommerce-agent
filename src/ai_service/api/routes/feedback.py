"""Feedback endpoints.

POST /v1/traces/{trace_id}/feedback — thumbs up/down on any traced AI response.
The app reads X-Trace-Id from the AI response and sends it back here. Stored as a
Langfuse score "user_feedback" (1 = 👍, 0 = 👎): average = satisfaction rate per
feature / model / prompt version / user in Langfuse dashboards.

Example:
    curl -X POST localhost:8100/v1/traces/$TRACE_ID/feedback \
      -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" \
      -H 'content-type: application/json' -d '{"rating": 1, "reason": "relevant"}'
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Path, status
from pydantic import BaseModel

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.observability.schema import ScoreName
from ai_service.observability.tracing import get_tracer
from ai_service.schemas.feedback import FeedbackIn
from ai_service.security.redaction import redact

router = APIRouter(prefix="/v1/traces", tags=["feedback"])

# OpenTelemetry trace id: 32 lowercase hex chars
TRACE_ID_PATTERN = r"^[0-9a-f]{32}$"


class FeedbackAccepted(BaseModel):
    accepted: bool


@router.post(
    "/{trace_id}/feedback", response_model=FeedbackAccepted, status_code=status.HTTP_202_ACCEPTED
)
async def submit_trace_feedback(
    body: FeedbackIn,
    trace_id: str = Path(pattern=TRACE_ID_PATTERN),
    ctx: RequestContext = Depends(get_ctx),  # noqa: B008
) -> FeedbackAccepted:
    """202: queued for Langfuse (sent in the background). accepted=false = tracing is off."""
    comment = " | ".join(redact(t)[:500] for t in (body.reason, body.comment) if t) or None
    accepted = get_tracer().score(
        ScoreName.USER_FEEDBACK,
        1.0 if body.rating == 1 else 0.0,
        trace_id=trace_id,
        comment=comment,
        metadata={"user_id": ctx.user_id, "role": ctx.role},
    )
    return FeedbackAccepted(accepted=accepted)


async def submit_feedback(message_id: str, body: Any, ctx: Any = None) -> Any:
    """POST /v1/messages/{id}/feedback — thumbs up/down + reason (chat; not implemented yet)."""
    raise NotImplementedError
