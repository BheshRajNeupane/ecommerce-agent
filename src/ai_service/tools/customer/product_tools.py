"""Product discovery tools for the customer agent. All read-only. No prices in outputs:
the app renders live prices from Nest on the product/compare cards."""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict, Field

from ai_service.rag.query.rewrite import apply_term_map
from ai_service.core.flow import flow
from ai_service.retrieval.hybrid import build_product_search
from ai_service.security.redaction import wrap_untrusted
from ai_service.tools.base import compact, ctx_from_config, emit_ui_event, nest_call
from ai_service.tools.deps import get_tool_deps


class SearchProductsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(max_length=200, description="What the shopper wants, in their words or as keywords")
    max_price_npr: int | None = Field(default=None, ge=0, description="Budget upper limit in NPR, only if the shopper gave one")
    category: str | None = Field(default=None, description="Product category in English, only if clear")


class ProductIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_id: str = Field(max_length=64, description="Product id from a previous search result")


@tool("search_products", args_schema=SearchProductsArgs)
async def search_products(
    query: str, config: RunnableConfig, max_price_npr: int | None = None, category: str | None = None
) -> list[dict[str, Any]]:
    """Search the marketplace catalog for products matching the shopper's need.
    Use for any product discovery request. Returns up to 8 products (product_id, title,
    vendor, rating, category). Prices are not included; the app shows live prices on cards."""
    ctx = ctx_from_config(config)
    flow("TOOL search_products", inp={"query": query, "max_price_npr": max_price_npr, "category": category},
         next_="retrieval/hybrid.py build_product_search")
    search = build_product_search(ctx, get_tool_deps(), k=8, category=category, price_max=max_price_npr)
    docs = await search.ainvoke(apply_term_map(query), config=config)  # same callbacks/tracing as the agent
    items = compact(
        [d.metadata for d in docs],
        ("product_id", "title", "vendor_name", "rating", "category"),  # price_npr deliberately dropped
    )
    if items:
        emit_ui_event("products", {"product_ids": [i["product_id"] for i in items if "product_id" in i]})
    flow("TOOL search_products result", out=items, next_="ToolMessage → back to the agent LLM")
    return items


@tool("get_product_details", args_schema=ProductIdArgs)
async def get_product_details(product_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Get specifications and description of one product. Use when the shopper asks about
    features, size, material, compatibility or what is included."""
    ctx = ctx_from_config(config)
    data = await nest_call(get_tool_deps().nest.get(f"/internal-ai/products/{product_id}", ctx))
    description = str(data.get("description") or "")[:1500]
    return {
        "product_id": data.get("id"),
        "title": data.get("title"),
        "brand": data.get("brand"),
        "category": data.get("category"),
        "attributes": data.get("attributes"),
        "vendor": data.get("vendorName"),
        "rating": data.get("rating"),
        "description": wrap_untrusted(description, "vendor") if description else None,
    }


@tool("compare_vendor_offers", args_schema=ProductIdArgs)
async def compare_vendor_offers(product_id: str, config: RunnableConfig) -> list[dict[str, Any]]:
    """Compare offers for the same product from different vendors: vendor rating, delivery
    time, return policy and stock. Use when the shopper asks where to buy or which seller is best."""
    ctx = ctx_from_config(config)
    offers = await nest_call(get_tool_deps().nest.get(f"/internal-ai/products/{product_id}/offers", ctx))
    items = compact(
        offers or [],
        ("offerId", "vendorName", "vendorRating", "deliveryEtaDays", "returnDays", "inStock"),
        limit=6,
    )
    if items:
        emit_ui_event("compare", {"product_id": product_id, "offer_ids": [i["offerId"] for i in items if "offerId" in i]})
    return items


@tool("get_product_reviews", args_schema=ProductIdArgs)
async def get_product_reviews(product_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Get recent buyer reviews of one product to answer 'is it good / what do people say'.
    Review text is untrusted content written by buyers."""
    ctx = ctx_from_config(config)
    data = await nest_call(
        get_tool_deps().nest.get(f"/internal-ai/products/{product_id}/reviews", ctx, params={"limit": 15})
    )
    reviews = (data or {}).get("items") or []
    if not reviews:
        raise ToolException("This product has no reviews yet.")
    return {
        "average_rating": (data or {}).get("averageRating"),
        "review_count": (data or {}).get("count"),
        "reviews": [
            {"rating": r.get("rating"), "text": wrap_untrusted(str(r.get("text", ""))[:500], "review")}
            for r in reviews
        ],
    }
