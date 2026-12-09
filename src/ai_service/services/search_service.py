"""Smart search use case.

    query ─ understand_query (rules, or Haiku if natural language; Redis-cached)
          ─ request filters from Nest override what the LLM guessed
          ─ hybrid search (keyword + vector → RRF → rerank)
          ─ 0 hits? relax_and_retry: drop strict filters, search again
          → ranked product ids (Nest adds live price/stock)

Langfuse: the caller opens the trace (route); this service adds child spans/observations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableConfig

from ai_service.core.context import RequestContext
from ai_service.observability.schema import ScoreName
from ai_service.observability.tracing import LangfuseTracer, get_tracer
from ai_service.rag.query.rewrite import apply_term_map
from ai_service.rag.query.understanding import needs_llm, understand_query
from ai_service.retrieval.hybrid import build_product_search
from ai_service.retrieval.product_retriever import ProductRetriever
from ai_service.schemas.search import ParsedQuery, SearchHit, SearchRequest, SearchResponse

SearchFactory = Callable[..., Runnable[str, list[Document]]]

# Only these request filters are honoured; anything else from the caller is ignored.
_FILTER_KEYS = ("category", "price_min", "price_max", "brand", "color")


def _to_hits(docs: list[Document]) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for rank, d in enumerate(docs):
        pid = d.metadata.get("product_id")
        if not pid:
            continue
        if "relevance_score" in d.metadata:
            score, source = float(d.metadata["relevance_score"]), "rerank"
        elif d.metadata.get("score") is not None:
            score, source = float(d.metadata["score"]), str(d.metadata.get("retriever", "vector"))
        else:  # keyword hits carry no score: use rank so order is preserved
            score, source = 1.0 / (rank + 1), str(d.metadata.get("retriever", "keyword"))
        hits.append(SearchHit(product_id=str(pid), score=score, source=source))
    return hits


def _query_text(parsed: ParsedQuery) -> str:
    """Brand/colour aren't index filters yet, so they go into the query text."""
    return " ".join(p for p in (parsed.brand, parsed.color, parsed.keywords) if p)


class SmartSearchService:
    def __init__(
        self,
        deps: Any,
        *,
        search_factory: SearchFactory | None = None,
        tracer: LangfuseTracer | None = None,
    ) -> None:
        self.deps = deps
        self.tracer = tracer or get_tracer()
        self.search_factory = search_factory or (
            lambda ctx, **kw: build_product_search(ctx, self.deps, **kw)
        )

    async def search(self, ctx: RequestContext, req: SearchRequest) -> SearchResponse:
        """understand → hybrid → rerank → zero-result recovery."""
        # one Langfuse handler for every LangChain call below
        config = self.tracer.langchain_config()

        with self.tracer.trace_step(
            "understand_query", input={"needs_llm": needs_llm(req.query)}
        ) as step:
            parsed = await understand_query(req.query, self.deps.redis, config=config)
            overrides = {
                k: v for k, v in req.filters.items() if k in _FILTER_KEYS and v is not None
            }
            if overrides:
                parsed = parsed.model_copy(update=overrides)
            step.set_output(parsed.model_dump(exclude_none=True))

        docs = await self._run(ctx, parsed, req.limit, config, run_name="hybrid_search")
        fallback_used = False
        if not docs:
            docs = await self.relax_and_retry(ctx, parsed, req.limit, config)
            fallback_used = True
        # 1/0 per request → "zero-result rate" chart in Langfuse, no extra infra
        self.tracer.score(ScoreName.SEARCH_ZERO_RESULTS, 1.0 if fallback_used else 0.0)

        return SearchResponse(hits=_to_hits(docs), parsed=parsed, fallback_used=fallback_used)

    async def relax_and_retry(
        self, ctx: RequestContext, parsed: ParsedQuery, limit: int, config: RunnableConfig
    ) -> list[Document]:
        """Drop strict filters when 0 hits: better 'close matches' than an empty page."""
        relaxed = parsed.model_copy(
            update={"category": None, "price_min": None, "brand": None, "color": None}
        )
        return await self._run(ctx, relaxed, limit, config, run_name="hybrid_search_relaxed")

    async def vector_search(self, req: SearchRequest) -> SearchResponse:
        """Semantic top-k only (Nest merges with its own Typesense results)."""
        retriever = ProductRetriever(
            client=self.deps.qdrant, embedder=self.deps.embedder, k=req.limit
        )
        docs = await retriever.ainvoke(
            apply_term_map(req.query), config=self.tracer.langchain_config(run_name="vector_search")
        )
        return SearchResponse(hits=_to_hits(docs))

    async def _run(
        self,
        ctx: RequestContext,
        parsed: ParsedQuery,
        limit: int,
        config: RunnableConfig,
        *,
        run_name: str,
    ) -> list[Document]:
        search = self.search_factory(
            ctx,
            k=limit,
            category=parsed.category,
            price_min=parsed.price_min,
            price_max=parsed.price_max,
        )
        # run_name = what this step is called in the Langfuse trace tree
        return await search.ainvoke(_query_text(parsed), config={**config, "run_name": run_name})
