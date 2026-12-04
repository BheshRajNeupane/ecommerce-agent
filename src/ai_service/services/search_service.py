"""Smart search use case."""

from __future__ import annotations

from typing import Any

class SmartSearchService:

    def __init__(self, rt: Any) -> None:
        """Bind runtime."""
        raise NotImplementedError

    async def search(self, ctx: Any, req: Any) -> Any:
        """understand → hybrid → rerank → zero-result recovery."""
        raise NotImplementedError

    async def relax_and_retry(self, ctx: Any, parsed: Any) -> Any:
        """Drop strict filters when 0 hits."""
        raise NotImplementedError

