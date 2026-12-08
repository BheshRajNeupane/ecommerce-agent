"""Role → tool list. A role's agent only ever sees (and can only call) its own tools.

Tool ORDER is fixed on purpose: tools are part of the prompt-cache prefix, so a changing
order would invalidate the cache on every request.
"""

from functools import lru_cache

from langchain_core.tools import BaseTool

from ai_service.tools.customer.order_tools import (
    get_my_orders,
    prepare_add_to_cart,
    prepare_cancel_order,
    track_shipment,
)
from ai_service.tools.customer.product_tools import (
    compare_vendor_offers,
    get_product_details,
    get_product_reviews,
    search_products,
)
from ai_service.tools.customer.support_tools import create_support_ticket, faq_lookup

# Tools that call Nest's /internal-ai/* API. In AI-only mode (NEST_ENABLED=false) they can't run.
NEEDS_NEST = frozenset({
    "get_product_details", "compare_vendor_offers", "get_product_reviews",
    "get_my_orders", "track_shipment", "prepare_cancel_order", "prepare_add_to_cart",
    "create_support_ticket",
})


def _harden(tools: list[BaseTool]) -> tuple[BaseTool, ...]:
    """Errors go back to the model as the tool result (it can apologise, fix args or retry)
    instead of crashing the whole agent run:
    - handle_tool_error: ToolException raised inside a tool
    - handle_validation_error: the model sent arguments that don't match the schema
    """
    for t in tools:
        t.handle_tool_error = True
        t.handle_validation_error = True
    return tuple(tools)


@lru_cache
def customer_tools() -> tuple[BaseTool, ...]:
    return _harden(
        [
            search_products,
            get_product_details,
            compare_vendor_offers,
            get_product_reviews,
            faq_lookup,
            get_my_orders,
            track_shipment,
            prepare_cancel_order,
            prepare_add_to_cart,
            create_support_ticket,
        ]
    )


@lru_cache
def vendor_tools() -> tuple[BaseTool, ...]:
    return ()  # roadmap phase 5: tools/vendor/vendor_tools.py


@lru_cache
def admin_tools() -> tuple[BaseTool, ...]:
    return ()  # roadmap phase 5: tools/admin/admin_tools.py


def tools_for_role(role: str) -> tuple[BaseTool, ...]:
    if role == "customer":
        return customer_tools()
    if role == "vendor":
        return vendor_tools()
    if role == "admin":
        return admin_tools()
    raise ValueError(f"Unknown role: {role}")


def available_tools(role: str, *, nest_enabled: bool) -> tuple[BaseTool, ...]:
    """Only offer tools that can actually run here. A model shown a tool that always fails
    wastes a turn and confuses the shopper."""
    tools = tools_for_role(role)
    if nest_enabled:
        return tools
    return tuple(t for t in tools if t.name not in NEEDS_NEST)
