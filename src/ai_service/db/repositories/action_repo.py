"""Agent action audit."""

from __future__ import annotations

from typing import Any

class ActionRepository:

    def __init__(self, session: Any) -> None:
        """Bind session."""
        raise NotImplementedError

    async def record_proposed(self, thread_id: str, action_type: str, external_action_id: str, summary: dict[str, Any]) -> Any:
        """Insert proposed action."""
        raise NotImplementedError

    async def set_status(self, external_action_id: str, status: str) -> None:
        """approved/rejected/committed/..."""
        raise NotImplementedError

