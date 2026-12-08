"""Keyword side of hybrid search: Typesense results via Nest, as a LangChain retriever.

Nest contract:  GET /internal-ai/search/keyword?q=&limit=&category=&priceMax=
                → {"items": [{"productId", "title", "vendorName", "rating", "category", "priceNpr"}]}
"""

from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from ai_service.core.flow import flow


class KeywordRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    nest: Any  # NestClient
    ctx: Any  # RequestContext (built per request)
    k: int = 20
    category: str | None = None
    price_max: int | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("KeywordRetriever is async-only; use ainvoke")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        params = {"q": query, "limit": self.k, "category": self.category, "priceMax": self.price_max}
        flow("KeywordRetriever (keyword side)", inp=params, next_="tools/nest_client.py GET /internal-ai/search/keyword")
        data = await self.nest.get(
            "/internal-ai/search/keyword", self.ctx, params={k: v for k, v in params.items() if v is not None}
        )
        docs: list[Document] = []
        for item in (data or {}).get("items", []):
            if item.get("productId") is None:
                continue
            docs.append(
                Document(
                    page_content=str(item.get("title") or ""),
                    metadata={
                        "product_id": str(item["productId"]),
                        "title": item.get("title"),
                        "vendor_name": item.get("vendorName"),
                        "rating": item.get("rating"),
                        "category": item.get("category"),
                        "price_npr": item.get("priceNpr"),
                        "retriever": "keyword",
                    },
                )
            )
        flow("KeywordRetriever result", out=docs, next_="RRF merge with vector side")
        return docs
