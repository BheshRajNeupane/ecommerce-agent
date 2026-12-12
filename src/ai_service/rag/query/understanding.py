"""Query understanding: shopper text → ParsedQuery (keywords + filters).

Flow:  normalise → simple query? skip LLM → Redis cache → understanding_chain → cache
The chain has its own fallback; this module adds the cache and the latency budget.
"""

import asyncio
import hashlib
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.chains.query import understanding_chain
from ai_service.core.logging import get_logger
from ai_service.prompts.registry import prompt_version
from ai_service.rag.query.rewrite import apply_term_map, normalise
from ai_service.schemas.search import ParsedQuery
from ai_service.settings import get_settings

log = get_logger(__name__)

_HAS_NUMBER = re.compile(r"\d")
# Whole words only: substring checks would match "rs" inside "colors"
_NL_WORDS = frozenset({
    "under", "below", "above", "between", "less", "rs", "npr",          # explicit budget
    # price intent: "affordable"/"budget" were missed before (found by evals/query_routing)
    "cheap", "cheapest", "cheaper", "affordable", "inexpensive", "budget",
    "best", "gift", "for",                                              # ranking / gift / use-case
})


def needs_llm(query: str) -> bool:
    """Short keyword queries ("nike shoes") go straight to search; natural-language ones
    ("gift for dad under 5000") need parsing. Keeps p95 latency low and cost near zero."""
    q = normalise(query)
    words = q.split(" ")
    if len(words) >= 4:
        return True
    return bool(_HAS_NUMBER.search(q)) or any(w in _NL_WORDS for w in words)


def _cache_key(query: str) -> str:
    digest = hashlib.sha256(query.encode()).hexdigest()[:24]
    return f"qu:{prompt_version('query_understanding')}:{digest}"  # new prompt → new cache


async def understand_query(
    query: str, redis: Any | None = None, *, config: RunnableConfig | None = None
) -> ParsedQuery:
    """config: pass callbacks (e.g. Langfuse) so the LLM call is traced."""
    norm = normalise(query)
    mapped = apply_term_map(norm)
    fallback = ParsedQuery(keywords=mapped)
    if not needs_llm(norm):
        return fallback

    key = _cache_key(norm)
    if redis is not None:
        try:
            if cached := await redis.get(key):
                return ParsedQuery.model_validate_json(cached)
        except Exception as exc:
            log.warning("query_cache_read_failed", error=str(exc))

    settings = get_settings()
    # prompt name/version on the generation → compare prompt changes in Langfuse
    config = {
        **(config or {}),
        "metadata": {
            **(config or {}).get("metadata", {}),
            "prompt_name": "query_understanding",
            "prompt_version": prompt_version("query_understanding"),
        },
    }
    try:
        parsed = await asyncio.wait_for(
            understanding_chain().ainvoke({"query": mapped}, config=config),
            timeout=settings.query_llm_timeout_s,
        )
    except TimeoutError:
        log.warning("query_understanding_timeout")
        return fallback

    if not parsed.keywords.strip():
        return fallback
    if redis is not None:
        try:
            await redis.set(key, parsed.model_dump_json(), ex=settings.query_cache_ttl_s)
        except Exception as exc:
            log.warning("query_cache_write_failed", error=str(exc))
    return parsed
