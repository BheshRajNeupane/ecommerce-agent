"""Hybrid product search built only from LangChain parts.

    query ─┬─ KeywordRetriever (Typesense via Nest) ─┐
           └─ ProductRetriever (Qdrant vectors) ─────┴─ EnsembleRetriever (weighted RRF, dedupe by product_id)
                                                        └─ ContextualCompressionRetriever (cross-encoder rerank)
                                                           └─ top k

Graceful degradation with .with_fallbacks():
    reranker down  → ensemble order
    Nest/Typesense down → vector only
"""

from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda

from ai_service.retrieval.compat import ContextualCompressionRetriever, EnsembleRetriever
from ai_service.core.flow import flow
from ai_service.retrieval.keyword_search import KeywordRetriever
from ai_service.retrieval.product_retriever import ProductRetriever

# Vector search usually understands intent better ("gift for trekker"); keyword search wins
# on exact names/models ("iphone 15 pro"). Tune with the search eval set.
KEYWORD_WEIGHT = 0.4
VECTOR_WEIGHT = 0.6


def _top_k(k: int) -> RunnableLambda[list[Document], list[Document]]:
    def take(docs: list[Document]) -> list[Document]:
        top = list(docs)[:k]
        flow(f"hybrid search final top_k={k}", inp=docs, out=top, next_="caller (tool / shopping list service)")
        return top

    return RunnableLambda(take)

def build_product_search(
    ctx: Any,
    deps: Any,
    *,
    k: int = 8,
    candidates: int = 30,
    category: str | None = None,
    price_max: int | None = None,
    price_min: int | None = None,
) -> Runnable[str, list[Document]]:
    """Return a runnable: query (str) → ranked product Documents (metadata has product_id)."""
    reranker = getattr(deps, "reranker", None)
    flow("build_product_search", inp={"k": k, "candidates": candidates, "category": category,
                                      "price_max": price_max, "price_min": price_min},
         out={"keyword_side": deps.nest is not None, "vector_side": True, "reranker": reranker is not None},
         next_="query str → retrievers (keyword via Nest + vector via Qdrant) → RRF merge → rerank → top k")
    vector = ProductRetriever(
        client=deps.qdrant, embedder=deps.embedder, k=candidates,
        category=category, price_max=price_max, price_min=price_min,
    )
    if deps.nest is None:
        # AI-only test mode (NEST_ENABLED=false): no Typesense keyword side, vector search only
        merged: Runnable[str, list[Document]] = vector
    else:
        keyword = KeywordRetriever(nest=deps.nest, ctx=ctx, k=candidates, category=category, price_max=price_max)
        ensemble = EnsembleRetriever(
            retrievers=[keyword, vector], weights=[KEYWORD_WEIGHT, VECTOR_WEIGHT], id_key="product_id"
        )
        merged = ensemble.with_fallbacks([vector])  # keyword side failing must not kill search

    if reranker is None:
        return merged | _top_k(k)

    reranked = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=merged)
    return (reranked | _top_k(k)).with_fallbacks([merged | _top_k(k)])
