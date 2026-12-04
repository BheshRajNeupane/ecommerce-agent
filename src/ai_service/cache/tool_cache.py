"""Short-TTL cache for tool results."""

from __future__ import annotations

from typing import Any

def tool_key(tool_name: str, args: dict[str, Any], user_id: str | None = None) -> str:
    """Hash args (+user when personal)."""
    raise NotImplementedError

async def get_or_set(redis: Any, key: str, ttl_s: int, loader: Any) -> Any:
    """Return cached or call loader."""
    raise NotImplementedError

async def invalidate_product(redis: Any, product_id: str) -> None:
    """On product.updated event."""
    raise NotImplementedError

