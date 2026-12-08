"""Query rewriting: free rules first, LLM chain second (with built-in fallback)."""

import asyncio
import re

from ai_service.chains.query import rewrite_chain
from ai_service.core.logging import get_logger
from ai_service.core.flow import flow
from ai_service.settings import get_settings

log = get_logger(__name__)

# Common Romanised Nepali shopping words → English. Free, instant, no LLM call.
# Extend this from real zero-result queries in your search logs.
NEPALI_TERMS: dict[str, str] = {
    "jutta": "shoes",
    "chappal": "sandals",
    "jhola": "bag",
    "ghadi": "watch",
    "kapada": "clothes",
    "luga": "clothes",
    "chasma": "glasses",
    "topi": "cap",
    "mobile": "mobile phone",
    "sasto": "cheap",
    "ramro": "good",
}

_SPACES = re.compile(r"\s+")


def normalise(query: str) -> str:
    """Lowercase, trim, collapse spaces. Used as the cache key, so keep it deterministic."""
    return _SPACES.sub(" ", query.strip().lower())


def apply_term_map(query: str) -> str:
    """Replace known Romanised Nepali words (whole words only)."""
    words = normalise(query).split(" ")
    mapped = " ".join(NEPALI_TERMS.get(w, w) for w in words)
    flow("apply_term_map (Romanised Nepali → English, no LLM)", inp=query, out=mapped, next_="search / LLM")
    return mapped


async def rewrite_query(query: str) -> str:
    """Fix typos and translate. The chain already falls back to its input on LLM errors;
    the timeout here covers 'slow' (fallbacks only catch errors)."""
    ruled = apply_term_map(query)
    flow("rewrite_query", inp=ruled, next_="chains/query.py rewrite_chain → LLM (fast model)")
    try:
        rewritten = await asyncio.wait_for(
            rewrite_chain().ainvoke({"query": ruled}), timeout=get_settings().query_llm_timeout_s
        )
    except TimeoutError:
        log.warning("query_rewrite_timeout")
        return ruled
    flow("rewrite_query result", inp=ruled, out=rewritten or ruled, next_="caller")
    return rewritten or ruled
