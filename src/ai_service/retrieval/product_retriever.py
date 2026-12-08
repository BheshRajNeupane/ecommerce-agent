"""LangChain retriever over the Qdrant `products` collection.

Being a BaseRetriever means it works with any LangChain chain/tool, and LangSmith/Langfuse
traces show retrieval as its own step.
"""

from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from ai_service.retrieval.filters import product_filter
from ai_service.core.flow import flow
from ai_service.retrieval.vector_search import search

# Payload fields that are safe and useful to pass on as metadata
# price_npr is an index-time snapshot: used only for budget pre-checks, never shown to users.
_META_FIELDS = ("product_id", "title", "vendor_id", "vendor_name", "category", "brand", "rating", "price_npr")


class ProductRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any  # AsyncQdrantClient
    embedder: Any  # TEIEmbeddings
    collection: str = "products"
    k: int = 20
    category: str | None = None
    price_max: int | None = None
    price_min: int | None = None
    vendor_id: str | None = None
    score_threshold: float | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("ProductRetriever is async-only; use `await retriever.ainvoke(query)`")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        flow("ProductRetriever (vector side)", inp=query,
             note=f"filters: category={self.category} price_max={self.price_max} price_min={self.price_min}",
             next_="rag/embeddings.py aembed_query → retrieval/vector_search.py search")
        vector = await self.embedder.aembed_query(query)
        hits = await search(
            self.client,
            self.collection,
            vector,
            limit=self.k,
            query_filter=product_filter(
                category=self.category,
                vendor_id=self.vendor_id,
                price_max=self.price_max,
                price_min=self.price_min,
            ),
            score_threshold=self.score_threshold,
        )
        docs: list[Document] = []
        for hit in hits:
            payload = hit["payload"]
            metadata = {k: payload.get(k) for k in _META_FIELDS if k in payload}
            metadata["score"] = hit["score"]
            metadata["retriever"] = "vector"
            docs.append(Document(page_content=str(payload.get("text") or payload.get("title") or ""), metadata=metadata))
        flow("ProductRetriever result", out=docs, note=f"{len(docs)} hit(s)", next_="RRF merge / rerank / top_k")
        return docs
