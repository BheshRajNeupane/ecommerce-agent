"""Replay missed SSE events after reconnect."""

from __future__ import annotations

from typing import Any

async def append(redis: Any, thread_id: str, event: dict[str, Any]) -> str:
    """XADD with 5 min TTL; returns event id."""
    raise NotImplementedError

async def replay(redis: Any, thread_id: str, last_event_id: str) -> list[dict[str, Any]]:
    """Events after last id."""
    raise NotImplementedError

