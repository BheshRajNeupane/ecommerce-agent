"""Scenario: shopper uploads a shopping list / estimate PDF → product plan.

    PDF ─ PyPDFLoader ─ text ─ shopping_list_chain (LLM, structured) ─ items
        └ per item (RunnableLambda.abatch, 4 at a time):
             budget per unit (CODE, not LLM)
             → hybrid search with price_max = budget
             → nothing within budget? search again without the cap → "above_budget"
        └ ShoppingPlan (product ids + status + warnings)

The LLM only reads the document. Budget maths, matching and status are deterministic code.
Prices/totals shown to the shopper come from Nest when the app renders the product ids.
"""

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda

from ai_service.chains.shopping_list import shopping_list_chain
from ai_service.core.context import RequestContext
from ai_service.core.errors import UnprocessableError
from ai_service.core.logging import get_logger
from ai_service.observability.tracing import LangfuseTracer, get_tracer
from ai_service.prompts.registry import prompt_version
from ai_service.rag.loaders import documents_to_text, load_pdf
from ai_service.rag.query.rewrite import apply_term_map
from ai_service.retrieval.hybrid import build_product_search
from ai_service.schemas.shopping_list import PlannedItem, ShoppingItem, ShoppingList, ShoppingPlan
from ai_service.security.redaction import redact, wrap_untrusted
from ai_service.settings import get_settings

log = get_logger(__name__)

SearchFactory = Callable[..., Runnable[str, list[Document]]]
PRODUCTS_PER_ITEM = 3


def unit_budget(item: ShoppingItem) -> int | None:
    """Per-unit price cap. 'bottle x2 - 500' → 250. Done in code so the maths is always right."""
    if item.unit_budget_npr is not None:
        return item.unit_budget_npr
    if item.line_budget_npr is not None:
        return item.line_budget_npr // max(item.quantity, 1)
    return None


def prepare_document(text: str) -> str:
    """Exactly what the extraction LLM receives. Shared with evals so they test production input.
    redact: phone numbers/emails on quotations never reach the LLM.
    wrap: the text is data, not instructions (prompt-injection defence)."""
    return wrap_untrusted(redact(text), "user_upload")


def _ids(docs: list[Document]) -> list[str]:
    return [str(d.metadata["product_id"]) for d in docs if d.metadata.get("product_id")]


class ShoppingListService:
    def __init__(
        self,
        deps: Any,
        *,
        extract_chain: Runnable[dict[str, Any], ShoppingList] | None = None,
        search_factory: SearchFactory | None = None,
        max_items: int = 20,
        concurrency: int = 4,
        tracer: LangfuseTracer | None = None,
    ) -> None:
        self.deps = deps
        self.tracer = tracer or get_tracer()
        self.extract_chain = extract_chain or shopping_list_chain()
        self.search_factory = search_factory or (
            lambda ctx, **filters: build_product_search(ctx, self.deps, k=PRODUCTS_PER_ITEM, **filters)
        )
        self.max_items = max_items
        self.concurrency = concurrency

    async def plan_from_pdf(self, ctx: RequestContext, data: bytes) -> ShoppingPlan:
        s = get_settings()
        docs = await load_pdf(data, max_bytes=s.upload_max_bytes, max_pages=s.upload_max_pages)
        text = documents_to_text(docs, s.upload_max_chars)
        if not text.strip():
            raise UnprocessableError(
                "This PDF has no readable text (it may be a scanned image). Upload a text PDF or type your list.",
                code="no_text",
            )
        return await self.plan_from_text(ctx, text)

    async def plan_from_text(self, ctx: RequestContext, text: str) -> ShoppingPlan:
        document = prepare_document(text)
        # tracer.langchain_config() adds the Langfuse handler (no-op if tracing is off): the extract
        # LLM call, its retry and the Opus fallback all show up as child observations.
        shopping: ShoppingList = await self.extract_chain.ainvoke(
            {"document": document}, config=self.tracer.langchain_config(
                run_name="extract_shopping_list",
                metadata={
                    "prompt_name": "shopping_list_extract",
                    "prompt_version": prompt_version("shopping_list_extract"),
                },
            )
        )

        warnings: list[str] = []
        items = shopping.items
        if not items:
            return ShoppingPlan(items=[], warnings=["No shopping items were found in this document."])
        if len(items) > self.max_items:
            warnings.append(f"Only the first {self.max_items} items were planned.")
            items = items[: self.max_items]

        async def plan_one(item: ShoppingItem) -> PlannedItem:
            return await self._plan_item(ctx, item)

        # LCEL batch: runs items concurrently, at most `concurrency` at a time
        planned: list[PlannedItem] = await RunnableLambda(plan_one).abatch(
            items, config=self.tracer.langchain_config(max_concurrency=self.concurrency, run_name="plan_item")
        )

        for p in planned:
            if p.status == "above_budget":
                warnings.append(
                    f"No {p.item.name} found within Rs {p.max_unit_price_npr} each; showing the closest options above budget."
                )
            elif p.status == "not_found":
                warnings.append(f"No products found for {p.item.name}.")

        return ShoppingPlan(
            items=planned, total_budget_npr=shopping.total_budget_npr, notes=shopping.notes, warnings=warnings
        )

    async def _plan_item(self, ctx: RequestContext, item: ShoppingItem) -> PlannedItem:
        query = apply_term_map(" ".join(p for p in (item.name, item.attributes) if p))
        budget = unit_budget(item)
        try:
            docs = await self.search_factory(ctx, category=item.category, price_max=budget).ainvoke(query)
            if docs:
                return PlannedItem(item=item, max_unit_price_npr=budget, status="matched", product_ids=_ids(docs))
            if budget is not None:
                relaxed = await self.search_factory(ctx, category=item.category, price_max=None).ainvoke(query)
                if relaxed:
                    return PlannedItem(
                        item=item, max_unit_price_npr=budget, status="above_budget", product_ids=_ids(relaxed)
                    )
            return PlannedItem(item=item, max_unit_price_npr=budget, status="not_found")
        except Exception as exc:  # one failing item must not fail the whole plan
            log.warning("shopping_item_failed", item=item.name, error=str(exc))
            return PlannedItem(item=item, max_unit_price_npr=budget, status="skipped")
