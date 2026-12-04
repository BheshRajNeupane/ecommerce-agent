"""Qdrant connection + collections."""

from __future__ import annotations

from typing import Any

COLLECTIONS = {"products": "product vectors", "documents": "FAQ/CMS/policy chunks (LlamaIndex)", "reviews": "review chunks", "semantic_cache": "cached Q/A"}

def create_qdrant(url: str, api_key: str | None) -> Any:
    """AsyncQdrantClient."""
    raise NotImplementedError

async def ensure_collections(client: Any, dim: int) -> None:
    """Create collections (cosine) + payload indexes (vendor_id, category, status, locale)."""
    raise NotImplementedError

