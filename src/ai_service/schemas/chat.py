"""Chat request/response + SSE event shapes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

class ChatRequest(BaseModel):
    """POST /v1/chat body."""

    message: str
    thread_id: str | None = None
    channel: Literal['web', 'app'] = 'web'


class ResumeRequest(BaseModel):
    """POST /v1/chat/resume body."""

    thread_id: str
    action_id: str
    decision: Literal['approve', 'reject']


class AgentEvent(BaseModel):
    """One SSE event: meta | token | tool_start | products | compare | confirm | error | done."""

    type: str
    data: dict[str, Any] = {}


