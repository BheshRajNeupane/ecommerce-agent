"""Queue ai-embed-product."""

from __future__ import annotations

from typing import Any

async def handle_embed_product(job: Any, token: str) -> str:
    """hash check → embed → Qdrant upsert; inactive → delete."""
    raise NotImplementedError

