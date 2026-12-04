import pytest
from langchain_core.tools import ToolException

from ai_service.tools.base import ctx_from_config
from ai_service.tools.customer.order_tools import prepare_cancel_order
from ai_service.tools.customer.product_tools import search_products
from ai_service.tools.registry import customer_tools, tools_for_role


def test_config_is_not_a_model_argument():
    # The model must never see or set identity; config is injected by our code.
    assert set(search_products.args) == {"query", "max_price_npr", "category"}
    assert "config" not in prepare_cancel_order.args


def test_ctx_required():
    with pytest.raises(ToolException):
        ctx_from_config({"configurable": {}})


async def test_search_products_uses_ctx_and_term_map(ctx, fake_deps):
    deps = fake_deps(
        payloads=[{"product_id": "p1", "title": "Trekking Shoes", "vendor_name": "V1", "rating": 4.5, "price_npr": 4000}],
        nest={"/internal-ai/search/keyword": {"items": []}},  # keyword side returns nothing
    )
    result = await search_products.ainvoke({"query": "jutta"}, config={"configurable": {"ctx": ctx}})
    assert result == [{"product_id": "p1", "title": "Trekking Shoes", "vendor_name": "V1", "rating": 4.5}]
    assert "price_npr" not in result[0]  # prices never go to the model
    assert deps.embedder.queries == ["shoes"]


async def test_prepare_cancel_only_prepares(ctx, fake_deps):
    deps = fake_deps(nest={"/internal-ai/orders/o1/prepare-cancel": {"actionId": "a1", "summary": {"refund": "..."}}})
    result = await prepare_cancel_order.ainvoke({"order_id": "o1"}, config={"configurable": {"ctx": ctx}})
    assert result == {"action_id": "a1", "requires_user_confirmation": True}
    assert deps.nest.calls == [("POST", "/internal-ai/orders/o1/prepare-cancel")]


def test_registry():
    tools = customer_tools()
    assert all(t.handle_tool_error for t in tools)
    assert len({t.name for t in tools}) == len(tools)  # unique names
    assert tools_for_role("vendor") == ()
