"""Thin async wrappers over Qdrant. Every function takes the client explicitly (easy to test)."""

import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient, models

_NAMESPACE = uuid.UUID("6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f")  # fixed: ids must stay stable forever


def point_id(kind: str, external_id: str) -> str:
    """Qdrant needs uint or UUID ids. uuid5 maps 'product:123' to the same UUID every time,
    so re-indexing overwrites instead of duplicating."""
    return str(uuid.uuid5(_NAMESPACE, f"{kind}:{external_id}"))


async def search(
    client: AsyncQdrantClient,
    collection: str,
    vector: list[float],
    limit: int,
    query_filter: models.Filter | None = None,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    result = await client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        query_filter=query_filter,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return [{"id": str(p.id), "score": float(p.score), "payload": p.payload or {}} for p in result.points]


async def upsert(client: AsyncQdrantClient, collection: str, points: list[dict[str, Any]]) -> None:
    """points: [{"id": str, "vector": list[float], "payload": dict}]"""
    if not points:
        return
    await client.upsert(
        collection_name=collection,
        points=[models.PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"]) for p in points],
        wait=True,
    )


async def get_payloads(
    client: AsyncQdrantClient, collection: str, ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Payloads by id (used for the content_hash 'skip if unchanged' check)."""
    if not ids:
        return {}
    records = await client.retrieve(collection_name=collection, ids=ids, with_payload=True)
    return {str(r.id): r.payload or {} for r in records}


async def delete(client: AsyncQdrantClient, collection: str, ids: list[str]) -> None:
    if not ids:
        return
    await client.delete(
        collection_name=collection, points_selector=models.PointIdsList(points=ids), wait=True
    )
