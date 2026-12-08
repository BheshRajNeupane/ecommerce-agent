"""Agentic RAG pipeline for questions (not product search):

    select sources → retrieve per source (in parallel) → synthesize with citations

Orders are NOT answered here: they need the user's live data through Nest tools.
"""

import asyncio
from typing import Any

from ai_service.core.logging import get_logger
from ai_service.core.flow import flow
from ai_service.rag.query.source_selector import select_sources
from ai_service.rag.synthesizer import synthesize_answer
from ai_service.retrieval.filters import document_filter, review_filter
from ai_service.retrieval.vector_search import search

log = get_logger(__name__)


async def _retrieve_docs(deps: Any, vector: list[float], locale: str | None) -> list[dict[str, Any]]:
    hits = await search(deps.qdrant, "documents", vector, limit=5, query_filter=document_filter(locale=locale))
    return [
        {"text": h["payload"].get("text"), "title": h["payload"].get("title"),
         "source": h["payload"].get("source"), "kind": "policy"}
        for h in hits
    ]


async def _retrieve_reviews(deps: Any, vector: list[float], product_id: str) -> list[dict[str, Any]]:
    hits = await search(deps.qdrant, "reviews", vector, limit=6, query_filter=review_filter(product_id))
    return [
        {"text": h["payload"].get("text"), "title": "Buyer review",
         "source": f"review:{h['payload'].get('review_id')}", "kind": "review"}
        for h in hits
    ]


async def answer_question(
    question: str, deps: Any, *, product_id: str | None = None, locale: str | None = None
) -> dict[str, Any]:
    flow("answer_question (RAG)", inp={"question": question, "product_id": product_id, "locale": locale},
         next_="rag/query/source_selector.py select_sources")
    sources = await select_sources(question)
    vector = await deps.embedder.aembed_query(question)

    tasks = []
    if "faq_policy" in sources:
        tasks.append(_retrieve_docs(deps, vector, locale))
    if "reviews" in sources and product_id:
        tasks.append(_retrieve_reviews(deps, vector, product_id))
    if not tasks:
        flow("answer_question: no searchable source", inp=sources,
             note="'products'/'orders' are not answered by RAG (search / Nest tools do that)", next_="return empty")
        return {"answer": None, "citations": [], "confident": False, "sources": sources}

    results = await asyncio.gather(*tasks, return_exceptions=True)
    chunks: list[dict[str, Any]] = []
    for r in results:
        if isinstance(r, Exception):
            log.warning("rag_retrieval_failed", error=str(r))
            continue
        chunks.extend(r)

    flow("retrieved chunks", out=chunks, next_="rag/synthesizer.py synthesize_answer")
    answer = await synthesize_answer(question, chunks)
    result = {**answer, "sources": sources}
    flow("answer_question result", out=result, next_="API response")
    return result
