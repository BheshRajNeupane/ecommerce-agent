"""Chat use-case orchestration (routes stay thin)."""

from __future__ import annotations

from typing import Any

class ChatService:

    def __init__(self, rt: Any) -> None:
        """Bind runtime."""
        raise NotImplementedError

    async def start_turn(self, ctx: Any, body: Any) -> tuple[Any, Any]:
        """Get/create thread, save user msg + assistant placeholder."""
        raise NotImplementedError

    async def stream_turn(self, ctx: Any, thread_id: str, message_id: str, text: str) -> Any:
        """Async generator of SSE events from graph.astream."""
        raise NotImplementedError

    async def resume_turn(self, ctx: Any, body: Any) -> Any:
        """Command(resume=decision) → stream."""
        raise NotImplementedError

    async def persist_turn(self, message_id: str, text: str, blocks: list[Any], status: str, usage: dict[str, Any]) -> None:
        """Finalize assistant message (shielded from cancel)."""
        raise NotImplementedError

    async def enqueue_memory_extraction(self, thread_id: str, ctx: Any) -> None:
        """BullMQ job after session ends."""
        raise NotImplementedError

