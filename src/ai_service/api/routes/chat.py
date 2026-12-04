"""Chat endpoints (SSE streaming)."""

from __future__ import annotations

from typing import Any

async def chat_stream(body: Any, ctx: Any = None) -> Any:
    """POST /v1/chat — create/continue thread, save user msg, stream agent turn as SSE."""
    raise NotImplementedError

async def resume_chat(body: Any, ctx: Any = None) -> Any:
    """POST /v1/chat/resume — approve/reject pending action, resume interrupted graph."""
    raise NotImplementedError

async def cancel_turn(thread_id: str, ctx: Any = None) -> dict[str, str]:
    """POST /v1/chat/{thread_id}/cancel — stop a running turn."""
    raise NotImplementedError

