"""Qdrant connection + collections."""

from __future__ import annotations

import warnings
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from ai_service.core.flow import flow

COLLECTIONS = {"products": "product vectors", "documents": "FAQ/CMS/policy chunks (LlamaIndex)", "reviews": "review chunks", "semantic_cache": "cached Q/A"}

# Payload fields used in filters → keyword indexes (Qdrant filters faster with indexes)
_KEYWORD_INDEXES: dict[str, tuple[str, ...]] = {
    "products": ("status", "category", "vendor_id", "product_id"),
    "documents": ("locale", "doc_type"),
    "reviews": ("product_id",),
}


def create_qdrant(url: str, api_key: str | None) -> Any:
    """AsyncQdrantClient. url=':memory:' → in-process Qdrant (no docker, data lost on restart)."""
    if url == ":memory:":
        client = AsyncQdrantClient(location=":memory:")
    else:
        client = AsyncQdrantClient(url=url, api_key=api_key or None)
    flow("create_qdrant", inp={"url": url}, out={"mode": "in-memory" if url == ":memory:" else "server"},
         next_="ensure_collections")
    return client


async def ensure_collections(client: Any, dim: int) -> None:
    """Create collections (cosine) + payload indexes (vendor_id, category, status, locale)."""
    existing = {c.name for c in (await client.get_collections()).collections}
    created = []
    for name in COLLECTIONS:
        if name in existing:
            continue
        await client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        created.append(name)
        with warnings.catch_warnings():  # in-memory Qdrant ignores payload indexes and warns
            warnings.simplefilter("ignore", UserWarning)
            for field in _KEYWORD_INDEXES.get(name, ()):
                await client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)
            if name == "products":
                await client.create_payload_index(name, field_name="price_npr", field_schema=models.PayloadSchemaType.INTEGER)
    flow("ensure_collections", inp={"dim": dim}, out={"existing": sorted(existing), "created": created},
         next_="(optional) dev/seed.py seed_demo_data")
