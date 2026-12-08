"""Thin async wrappers over Qdrant. Every function takes the client explicitly (easy to test)."""

import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient, models
from ai_service.core.flow import flow

_NAMESPACE = uuid.UUID("6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f")  # fixed: ids must stay stable forever


def point_id(kind: str, external_id: str) -> str:
    """Qdrant needs uint or UUID ids. uuid5 maps 'product:123' to the same UUID every time,
    so re-indexing overwrites instead of duplicating."""
    return str(uuid.uuid5(_NAMESPACE, f"{kind}:{external_id}"))


def _filter_text(f: models.Filter | None) -> str:
    """'status = active AND category = shoes AND price_npr <= 5000' (for the console trace)."""
    if f is None or not f.must:
        return "none"
    parts = []
    for c in f.must:
        key = getattr(c, "key", "?")
        match = getattr(c, "match", None)
        rng = getattr(c, "range", None)
        if match is not None:
            parts.append(f"{key} = {getattr(match, 'value', match)}")
        elif rng is not None:
            if rng.gte is not None:
                parts.append(f"{key} >= {rng.gte}")
            if rng.lte is not None:
                parts.append(f"{key} <= {rng.lte}")
    return " AND ".join(parts)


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
    hits = [{"id": str(p.id), "score": float(p.score), "payload": p.payload or {}} for p in result.points]
    flow(f"Qdrant query_points collection='{collection}'",
         inp={"vector": vector, "limit": limit, "filter": _filter_text(query_filter)},
         out=[{"score": round(h["score"], 3), "title": h["payload"].get("title")} for h in hits[:5]],
         note=f"{len(hits)} hit(s) (showing up to 5)", next_="retriever converts hits → Documents")
    return hits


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
