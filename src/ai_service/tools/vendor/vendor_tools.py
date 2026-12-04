"""Vendor tools (scoped by ctx.vendor_id)."""

from __future__ import annotations

from typing import Any

async def get_sales_summary(period: str, config: Any) -> dict[str, Any]:
    """Sales KPIs."""
    raise NotImplementedError

async def generate_listing_draft(product_hint: str, config: Any) -> dict[str, Any]:
    """Title/description/attributes draft."""
    raise NotImplementedError

async def get_pricing_insight(product_id: str, config: Any) -> dict[str, Any]:
    """Price vs similar listings."""
    raise NotImplementedError

