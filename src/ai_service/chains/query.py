"""Search-side chains: rewrite, understanding, source selection.

Pattern in every chain:
    (prompt | model).with_retry(on bad output)  .with_fallbacks([cheap deterministic answer])
so the caller always gets a usable result, even when the LLM fails.
"""

from functools import lru_cache
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda

from ai_service.chains.common import PARSE_ERRORS, prompt
from ai_service.core.flow import flow
from ai_service.llm.messages import extract_text
from ai_service.llm.models import get_chat_model, get_structured_model
from ai_service.schemas.rag import SourceSelection
from ai_service.schemas.search import ParsedQuery


def _clean(text: str) -> str:
    return text.strip().strip('"').strip()


def _rewrite_fallback(x: dict[str, Any]) -> str:
    flow("FALLBACK rewrite: LLM failed → keep query unchanged", out=x["query"])
    return x["query"]


def _understanding_fallback(x: dict[str, Any]) -> ParsedQuery:
    out = ParsedQuery(keywords=x["query"])
    flow("FALLBACK understanding: LLM failed → keywords only, no filters", out=out,
         next_="hybrid search with plain keywords")
    return out


def _source_fallback(_: dict[str, Any]) -> SourceSelection:
    out = SourceSelection(sources=["products"])
    flow("FALLBACK source selection: LLM failed → products", out=out)
    return out


@lru_cache
def rewrite_chain() -> Runnable[dict[str, Any], str]:
    """{"query": str} → rewritten query (str). Fallback: the input query unchanged."""
    main = (
        prompt("query_rewrite", "{query}")
        | get_chat_model("query_rewrite")
        | RunnableLambda(lambda msg: _clean(extract_text(msg)))
    )
    return main.with_fallbacks([RunnableLambda(_rewrite_fallback)])


@lru_cache
def understanding_chain() -> Runnable[dict[str, Any], ParsedQuery]:
    """{"query": str} → ParsedQuery. Fallback: keywords only, no filters."""
    model = get_structured_model("query_understanding", ParsedQuery).with_retry(
        retry_if_exception_type=PARSE_ERRORS, stop_after_attempt=2
    )
    main = prompt("query_understanding", "{query}") | model
    return main.with_fallbacks([RunnableLambda(_understanding_fallback)])


@lru_cache
def source_selector_chain() -> Runnable[dict[str, Any], SourceSelection]:
    """{"question": str} → SourceSelection. Fallback: products."""
    main = prompt("source_selector", "{question}") | get_structured_model("source_selector", SourceSelection)
    return main.with_fallbacks([RunnableLambda(_source_fallback)])
