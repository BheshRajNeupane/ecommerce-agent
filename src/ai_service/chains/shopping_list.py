"""Extract a structured shopping list from document text.

Model fallback chain: Haiku (cheap, fast) → if its output still fails validation after a
retry, or the call errors → Opus (stronger, pricier). Most documents never reach Opus.
"""

from functools import lru_cache
from typing import Any

from langchain_core.runnables import Runnable

from ai_service.chains.common import PARSE_ERRORS, prompt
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
    """{"document": str} → ShoppingList."""
    return _extractor("shopping_list_extract").with_fallbacks([_extractor("shopping_list_extract_strong")])
