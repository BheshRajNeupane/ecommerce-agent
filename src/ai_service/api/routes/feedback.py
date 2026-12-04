"""Message feedback."""

from __future__ import annotations

from typing import Any

async def submit_feedback(message_id: str, body: Any, ctx: Any = None) -> Any:
    """POST /v1/messages/{id}/feedback — thumbs up/down + reason."""
    raise NotImplementedError

