"""Smart search endpoints (called by Nest global_search).

Example:
    curl -X POST localhost:8100/v1/search -H 'content-type: application/json' \
      -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" \
      -d '{"query":"waterproof trekking shoes under 5000","limit":5}'

Response header X-Trace-Id = Langfuse trace id (send it back with user feedback).
"""

from fastapi import APIRouter, Depends, Response

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.observability.schema import TRACE_HEADER, TraceMetadata
from ai_service.observability.tracing import get_tracer
from ai_service.schemas.search import SearchRequest, SearchResponse
from ai_service.services.search_service import SmartSearchService
from ai_service.tools.deps import get_tool_deps

router = APIRouter(prefix="/v1/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def smart_search(
    body: SearchRequest,
    response: Response,
    ctx: RequestContext = Depends(get_ctx),  # noqa: B008
) -> SearchResponse:
    """Query understanding + hybrid retrieval + rerank → ranked ids."""
    meta = TraceMetadata.from_ctx(ctx, feature="search", endpoint="POST /v1/search")
    # Search queries are short product text, useful when debugging bad results → traced
    # (the SDK mask still redacts emails/phones if someone types one).
    with get_tracer().trace_request(
        "search.smart",
        meta,
        input={"query": body.query, "limit": body.limit, "filters": body.filters},
    ) as trace:
        result = await SmartSearchService(get_tool_deps()).search(ctx, body)
        trace.set_output(
            {
                "hits": len(result.hits),
                "fallback_used": result.fallback_used,
                "top_ids": [h.product_id for h in result.hits[:5]],
            }
        )
    if trace.trace_id:
        response.headers[TRACE_HEADER] = trace.trace_id
    return result


@router.post("/vector", response_model=SearchResponse)
async def vector_search(
    body: SearchRequest,
    response: Response,
    ctx: RequestContext = Depends(get_ctx),  # noqa: B008
) -> SearchResponse:
    """Semantic top-k ids only (Nest merges with Typesense)."""
    meta = TraceMetadata.from_ctx(ctx, feature="search", endpoint="POST /v1/search/vector")
    with get_tracer().trace_request(
        "search.vector", meta, input={"query": body.query, "limit": body.limit}
    ) as trace:
        result = await SmartSearchService(get_tool_deps()).vector_search(body)
        trace.set_output({"hits": len(result.hits)})
    if trace.trace_id:
        response.headers[TRACE_HEADER] = trace.trace_id
    return result
