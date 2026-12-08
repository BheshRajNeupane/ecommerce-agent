"""Extract a structured shopping list from document text.

Model fallback chain: Haiku (cheap, fast) → if its output still fails validation after a
retry, or the call errors → Opus (stronger, pricier). Most documents never reach Opus.
"""

from functools import lru_cache
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda

from ai_service.chains.common import PARSE_ERRORS, prompt
from ai_service.core.flow import flow
from ai_service.llm.models import get_structured_model
from ai_service.schemas.shopping_list import ShoppingList

_HUMAN = "Document text:\n{document}"


def _extractor(route: str) -> Runnable[dict[str, Any], ShoppingList]:
    model = get_structured_model(route, ShoppingList).with_retry(
        retry_if_exception_type=PARSE_ERRORS, stop_after_attempt=2
    )
    return prompt("shopping_list_extract", _HUMAN) | model


@lru_cache
def shopping_list_chain() -> Runnable[dict[str, Any], ShoppingList]:
    """{"document": str} → ShoppingList.

    Fast model first; strong model if it errors OR returns 0 items (small models sometimes
    answer with an empty list for a real list). An empty list from the strong model is final.
    """
    fast = _extractor("shopping_list_extract")
    strong = _extractor("shopping_list_extract_strong")

    async def run(inputs: dict[str, Any]) -> ShoppingList:
        try:
            result: ShoppingList = await fast.ainvoke(inputs)
        except Exception as exc:
            flow("fast extractor failed", error=exc, next_="strong model (shopping_list_extract_strong)")
            return await strong.ainvoke(inputs)
        if result.items:
            return result
        flow("fast extractor returned 0 items", note="double-check with the strong model",
             next_="strong model (shopping_list_extract_strong)")
        return await strong.ainvoke(inputs)

    return RunnableLambda(run)
