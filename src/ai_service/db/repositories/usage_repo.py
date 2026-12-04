"""Cost ledger + tool audit writes."""

from __future__ import annotations

from typing import Any

class UsageRepository:

    def __init__(self, session: Any) -> None:
        """Bind session."""
        raise NotImplementedError

    async def record_llm_call(self, **fields: Any) -> None:
        """Insert ai.llm_call."""
        raise NotImplementedError

    async def record_tool_call(self, **fields: Any) -> None:
        """Insert ai.tool_call."""
        raise NotImplementedError

    async def spend_today(self, user_id: str) -> float:
        """Sum cost_usd today (budget checks)."""
        raise NotImplementedError

