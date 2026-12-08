"""Smart search endpoints (called by Nest global_search)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from langchain_core.documents import Document

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.core.flow import flow
from ai_service.rag.query.understanding import understand_query
from ai_service.retrieval.hybrid import build_product_search
from ai_service.schemas.search import SearchHit, SearchRequest, SearchResponse
from ai_service.tools.deps import get_tool_deps

router = APIRouter(prefix="/v1/search", tags=["search"])


def _hits(docs: list[Document]) -> list[SearchHit]:
    return [
        SearchHit(
            product_id=str(d.metadata["product_id"]),
            score=float(d.metadata.get("relevance_score") or d.metadata.get("score") or 0.0),
            source=str(d.metadata.get("retriever") or "hybrid"),
        )
        for d in docs
        if d.metadata.get("product_id")
    ]


_FILTER_KEYS = ("category", "price_min", "price_max")


@router.post("", response_model=SearchResponse)
async def smart_search(body: SearchRequest, ctx: RequestContext = Depends(get_ctx)) -> SearchResponse:
    """POST /v1/search — query understanding + hybrid retrieval + rerank → ranked ids."""
    flow("route POST /v1/search", inp=body, next_="rag/query/understanding.py understand_query")
    parsed = await understand_query(body.query)
    # Explicit filters from the caller (UI price slider, category menu) win over what the
    # LLM guessed from the text. Only known keys are used; anything else is ignored.
    explicit = {k: v for k, v in body.filters.items() if k in _FILTER_KEYS and v is not None}
    if explicit:
        parsed = parsed.model_copy(update=explicit)
        flow("explicit filters applied", inp=explicit, out=parsed,
             note="body.filters override the LLM's parsed values")
    deps = get_tool_deps()

    docs = await build_product_search(
        ctx, deps, k=body.limit, category=parsed.category,
        price_max=parsed.price_max, price_min=parsed.price_min,
    ).ainvoke(parsed.keywords)

    fallback_used = False
    if not docs and (parsed.category or parsed.price_max or parsed.price_min):
        flow("smart_search: 0 hits with filters", note="retry with keywords only (no filters)",
             next_="retrieval/hybrid.py build_product_search")
        docs = await build_product_search(ctx, deps, k=body.limit).ainvoke(parsed.keywords)
        fallback_used = True

    resp = SearchResponse(hits=_hits(docs), parsed=parsed, fallback_used=fallback_used)
    flow("route POST /v1/search response", out=resp, next_="JSON → caller (Nest adds live price/stock)")
    return resp


@router.post("/vector", response_model=SearchResponse)
async def vector_search(body: SearchRequest, ctx: RequestContext = Depends(get_ctx)) -> SearchResponse:
    """POST /v1/search/vector — semantic top-k ids only, no LLM (Nest merges with Typesense)."""
    from ai_service.retrieval.product_retriever import ProductRetriever

    flow("route POST /v1/search/vector", inp=body, next_="retrieval/product_retriever.py (vector only, no LLM)")
    deps = get_tool_deps()
    docs = await ProductRetriever(client=deps.qdrant, embedder=deps.embedder, k=body.limit).ainvoke(body.query)
    resp = SearchResponse(hits=_hits(docs))
    flow("route POST /v1/search/vector response", out=resp, next_="JSON → caller")
    return resp
