"""Order tools. Reads are scoped by the signed ctx (Nest enforces ownership).

Write tools are PREPARE-ONLY: Nest validates the action, computes amounts from the DB and
returns an action_id + summary. Nothing changes until the user approves the confirm card
and the graph calls the commit step (agents/common/interrupts.py). The model has no commit tool.
"""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from ai_service.tools.base import compact, ctx_from_config, emit_ui_event, nest_call
from ai_service.tools.deps import get_tool_deps


class MyOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(default=5, ge=1, le=10, description="How many recent orders to return")


class OrderIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(max_length=64, description="Order id from get_my_orders")


class CancelArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(max_length=64, description="Order id from get_my_orders")
    reason: str | None = Field(default=None, max_length=200, description="Shopper's reason, if given")


class AddToCartArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant_id: str = Field(max_length=64, description="Exact product variant id (size/color)")
    quantity: int = Field(default=1, ge=1, le=10)


@tool("get_my_orders", args_schema=MyOrdersArgs)
async def get_my_orders(config: RunnableConfig, limit: int = 5) -> list[dict[str, Any]]:
    """List the shopper's most recent orders with status. Use for 'where is my order',
    'my orders' or before tracking or cancelling an order."""
    ctx = ctx_from_config(config)
    orders = await nest_call(get_tool_deps().nest.get("/internal-ai/orders", ctx, params={"limit": limit}))
    return compact(orders or [], ("orderId", "status", "placedAt", "itemCount", "vendorName"), limit=limit)


@tool("track_shipment", args_schema=OrderIdArgs)
async def track_shipment(order_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Get delivery tracking for one of the shopper's orders: courier, current status and
    estimated delivery date."""
    ctx = ctx_from_config(config)
    data = await nest_call(get_tool_deps().nest.get(f"/internal-ai/orders/{order_id}/tracking", ctx))
    return {k: data.get(k) for k in ("orderId", "status", "courier", "lastEvent", "estimatedDelivery") if data.get(k)}


@tool("prepare_cancel_order", args_schema=CancelArgs)
async def prepare_cancel_order(order_id: str, config: RunnableConfig, reason: str | None = None) -> dict[str, Any]:
    """Prepare cancelling one of the shopper's orders. This does NOT cancel anything: the
    shopper sees a confirmation card with the refund details and must approve it."""
    ctx = ctx_from_config(config)
    data = await nest_call(
        get_tool_deps().nest.post(f"/internal-ai/orders/{order_id}/prepare-cancel", ctx, json={"reason": reason})
    )
    emit_ui_event("confirm", {"action_id": data.get("actionId"), "action_type": "cancel_order", "summary": data.get("summary")})
    return {"action_id": data.get("actionId"), "requires_user_confirmation": True}


@tool("prepare_add_to_cart", args_schema=AddToCartArgs)
async def prepare_add_to_cart(variant_id: str, config: RunnableConfig, quantity: int = 1) -> dict[str, Any]:
    """Prepare adding a product variant to the shopper's cart. This does NOT change the cart:
    the shopper confirms on a card first."""
    ctx = ctx_from_config(config)
    data = await nest_call(
        get_tool_deps().nest.post("/internal-ai/cart/prepare-add", ctx, json={"variantId": variant_id, "quantity": quantity})
    )
    emit_ui_event("confirm", {"action_id": data.get("actionId"), "action_type": "add_to_cart", "summary": data.get("summary")})
    return {"action_id": data.get("actionId"), "requires_user_confirmation": True}
