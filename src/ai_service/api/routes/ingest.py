"""Internal ingestion triggers (admin/internal only)."""

from __future__ import annotations

from typing import Any

async def reindex_product(product_id: str, ctx: Any = None) -> Any:
    """POST /v1/ingest/products/{id} — enqueue re-embed."""
    raise NotImplementedError

async def reindex_all_products(ctx: Any = None) -> Any:
    """POST /v1/ingest/products — enqueue full backfill."""
    raise NotImplementedError

async def reindex_documents(ctx: Any = None) -> Any:
    """POST /v1/ingest/documents — FAQ/CMS/policy via LlamaIndex pipeline."""
    raise NotImplementedError

