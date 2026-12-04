"""Shopping-list scenario: budget maths, statuses, upload validation (no LLM, no network)."""

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from ai_service.core.errors import PayloadTooLargeError, UnprocessableError
from ai_service.rag.loaders import validate_pdf
from ai_service.schemas.shopping_list import ShoppingItem, ShoppingList
from ai_service.services.shopping_list_service import ShoppingListService, unit_budget


def test_unit_budget():
    assert unit_budget(ShoppingItem(name="shoes", unit_budget_npr=300)) == 300
    assert unit_budget(ShoppingItem(name="bottle", quantity=2, line_budget_npr=500)) == 250
    assert unit_budget(ShoppingItem(name="pen")) is None


def test_validate_pdf_rejects_bad_uploads():
    with pytest.raises(UnprocessableError):
        validate_pdf(b"hello, not a pdf", max_bytes=1000, max_pages=10)
    with pytest.raises(PayloadTooLargeError):
        validate_pdf(b"%PDF-" + b"0" * 2000, max_bytes=1000, max_pages=10)


# Fake catalog: (product_id, name, price). Real search filters by price_max the same way.
CATALOG = [
    ("s1", "school shoes", 1200), ("s2", "school shoes", 900),
    ("b1", "school bag", 1400), ("b2", "school bag", 2500),
    ("w1", "water bottle", 220),
]


def fake_search_factory(ctx, *, category=None, price_max=None):
    async def run(query: str) -> list[Document]:
        return [
            Document(page_content=name, metadata={"product_id": pid})
            for pid, name, price in CATALOG
            if name in query and (price_max is None or price <= price_max)
        ]
    return RunnableLambda(run)


async def test_plan_statuses(ctx):
    extracted = ShoppingList(items=[
        ShoppingItem(name="school shoes", unit_budget_npr=300),            # nothing that cheap
        ShoppingItem(name="school bag", unit_budget_npr=1500),             # b1 fits
        ShoppingItem(name="water bottle", quantity=2, line_budget_npr=500),  # 250 each → w1
        ShoppingItem(name="unicorn lamp"),                                  # not in catalog
    ])
    service = ShoppingListService(
        deps=None,
        extract_chain=RunnableLambda(lambda _: extracted),
        search_factory=fake_search_factory,
    )
    plan = await service.plan_from_text(ctx, "school list ...")
    by_name = {p.item.name: p for p in plan.items}

    assert by_name["school shoes"].status == "above_budget"
    assert set(by_name["school shoes"].product_ids) == {"s1", "s2"}
    assert by_name["school bag"].status == "matched" and by_name["school bag"].product_ids == ["b1"]
    assert by_name["water bottle"].max_unit_price_npr == 250 and by_name["water bottle"].product_ids == ["w1"]
    assert by_name["unicorn lamp"].status == "not_found"
    assert any("Rs 300" in w for w in plan.warnings)


async def test_document_is_redacted_and_wrapped(ctx):
    seen: dict = {}

    def capture(inputs):
        seen.update(inputs)
        return ShoppingList(items=[])

    service = ShoppingListService(deps=None, extract_chain=RunnableLambda(capture), search_factory=fake_search_factory)
    plan = await service.plan_from_text(ctx, "Call 9812345678 for delivery. Shoes Rs 300")
    assert "9812345678" not in seen["document"]
    assert seen["document"].startswith("<untrusted_data")
    assert plan.warnings == ["No shopping items were found in this document."]
