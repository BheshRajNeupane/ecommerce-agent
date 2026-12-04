"""Message queries."""

from __future__ import annotations

from typing import Any

class MessageRepository:

    def __init__(self, session: Any) -> None:
        """Bind session."""
        raise NotImplementedError

    async def add(self, thread_id: str, seq: int, role: str, content: str, **fields: Any) -> Any:
        """Insert message."""
        raise NotImplementedError

    async def finalize(self, message_id: str, **fields: Any) -> None:
        """Set content/blocks/status/tokens after stream ends."""
        raise NotImplementedError

    async def list(self, thread_id: str, after_seq: int = 0, limit: int = 50) -> list[Any]:
        """Ordered by seq."""
        raise NotImplementedError

