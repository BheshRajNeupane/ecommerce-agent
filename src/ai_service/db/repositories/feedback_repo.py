"""Feedback upsert."""

from __future__ import annotations

from typing import Any

class FeedbackRepository:

    def __init__(self, session: Any) -> None:
        """Bind session."""
        raise NotImplementedError

    async def upsert(self, message_id: str, user_id: str, rating: int, reason: str | None, comment: str | None) -> None:
        """One feedback per user per message."""
        raise NotImplementedError

