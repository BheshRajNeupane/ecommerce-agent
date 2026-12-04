"""Smart search endpoints (called by Nest global_search)."""

from __future__ import annotations

from typing import Any

async def smart_search(body: Any, ctx: Any = None) -> Any:
    """POST /v1/search — query understanding + hybrid retrieval + rerank → ranked ids."""
    raise NotImplementedError

async def vector_search(body: Any, ctx: Any = None) -> Any:
    """POST /v1/search/vector — semantic top-k ids only (Nest merges with Typesense)."""
    raise NotImplementedError

