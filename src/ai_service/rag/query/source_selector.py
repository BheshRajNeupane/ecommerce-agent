"""Pick which knowledge sources to search for a question (rules first, LLM chain second)."""

import asyncio
import re

from ai_service.chains.query import source_selector_chain
from ai_service.core.logging import get_logger
from ai_service.core.flow import flow
from ai_service.rag.query.rewrite import normalise
from ai_service.schemas.rag import Source, SourceSelection
from ai_service.settings import get_settings

log = get_logger(__name__)

__all__ = ["Source", "SourceSelection", "rule_sources", "select_sources"]


def _phrases(*words: str) -> re.Pattern[str]:
    # \b word boundaries: "track" must not match "tracksuit", "cod" not "barcode"
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")


_RULES: list[tuple[re.Pattern[str], Source]] = [
    (_phrases("my order", "my orders", "track", "tracking", "delivery status", "where is my", "cancel my", "order status"), "orders"),
    (_phrases("return policy", "refund policy", "shipping", "delivery charge", "payment", "esewa", "khalti", "cod", "cash on delivery", "warranty", "exchange"), "faq_policy"),
    (_phrases("review", "reviews", "people say", "worth it", "quality of", "is it good"), "reviews"),
]


def rule_sources(question: str) -> list[Source]:
    q = normalise(question)
    return [source for pattern, source in _RULES if pattern.search(q)]


async def select_sources(question: str, intent: str | None = None) -> list[Source]:
    if ruled := rule_sources(question):
        flow("select_sources (regex rules, NO LLM)", inp=question, out=ruled, next_="rag/pipeline.py retrieve")
        return ruled
    if intent in ("browse", "gift", "compare", "specific"):
        return ["products"]
    flow("select_sources (no rule matched → LLM)", inp=question, next_="chains/query.py source_selector_chain")
    try:
        result = await asyncio.wait_for(
            source_selector_chain().ainvoke({"question": question}),
            timeout=get_settings().query_llm_timeout_s,
        )
    except TimeoutError:
        log.warning("source_selector_timeout")
        return ["products"]
    sources = list(dict.fromkeys(result.sources))  # dedupe, keep order
    flow("select_sources result", out=sources, next_="rag/pipeline.py retrieve")
    return sources
