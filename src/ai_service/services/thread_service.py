"""Thread history use cases."""

from __future__ import annotations

from typing import Any

class ThreadService:

    def __init__(self, rt: Any) -> None:
        """Bind runtime."""
        raise NotImplementedError

    async def delete_thread(self, ctx: Any, thread_id: str) -> None:
        """Soft delete + checkpointer.adelete_thread."""
        raise NotImplementedError

