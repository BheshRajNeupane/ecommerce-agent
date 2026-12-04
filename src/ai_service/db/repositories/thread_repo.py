"""Thread queries (always scoped by user)."""

from __future__ import annotations

from typing import Any

class ThreadRepository:

    def __init__(self, session: Any) -> None:
        """Bind session."""
        raise NotImplementedError

    async def create(self, ctx: Any, agent: str, title: str | None, channel: str) -> Any:
        """Insert thread."""
        raise NotImplementedError

    async def get_for_user(self, thread_id: str, ctx: Any) -> Any:
        """Owned, not deleted, else None."""
        raise NotImplementedError

    async def list_for_user(self, ctx: Any, limit: int, before: Any = None) -> list[Any]:
        """Newest first, cursor by last_message_at."""
        raise NotImplementedError

    async def next_seq(self, thread_id: str) -> int:
        """Atomic message_count+1 RETURNING (message ordering)."""
        raise NotImplementedError

    async def rename(self, thread_id: str, title: str) -> None:
        """Update title."""
        raise NotImplementedError

    async def archive(self, thread_id: str) -> None:
        """status=archived."""
        raise NotImplementedError

    async def soft_delete(self, thread_id: str) -> None:
        """status=deleted, deleted_at=now."""
        raise NotImplementedError

