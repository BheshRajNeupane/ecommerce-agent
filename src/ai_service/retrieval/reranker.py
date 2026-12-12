"""Cross-encoder reranking as a LangChain document compressor.

A bi-encoder (embeddings) finds candidates fast; a cross-encoder reads query + document
together and scores relevance much more accurately, but is slower → run it only on the
top ~30–50 candidates. Plugs into ContextualCompressionRetriever.

TEI contract: POST /rerank {"query", "texts", "truncate"} → [{"index", "score"}, ...]
"""

from collections.abc import Sequence

import httpx
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import PrivateAttr

from ai_service.observability.tracing import get_tracer


class TEIRerankCompressor(BaseDocumentCompressor):
    base_url: str
    top_n: int = 50  # keep all useful candidates; callers slice to their own k
    timeout_s: float = 5.0
    max_chars: int = 2000  # per document, keeps the request small

    _client: httpx.AsyncClient | None = PrivateAttr(default=None)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url.rstrip("/"), timeout=self.timeout_s)
        return self._client

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        raise NotImplementedError("TEIRerankCompressor is async-only; use acompress_documents")

    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        if not documents:
            return []
        with get_tracer().trace_step(
            "rerank",
            input={"query": query, "candidates": len(documents)},
            metadata={"reranker": "tei", "top_n": self.top_n},
        ) as step:
            resp = await self._get_client().post(
                "/rerank",
                json={"query": query, "texts": [d.page_content[: self.max_chars] for d in documents], "truncate": True},
            )
            resp.raise_for_status()
            ranked = sorted(resp.json(), key=lambda r: r["score"], reverse=True)[: self.top_n]
            step.set_output(
                {
                    "returned": len(ranked),
                    "top": [
                        {"product_id": documents[r["index"]].metadata.get("product_id"), "score": round(float(r["score"]), 4)}
                        for r in ranked[:5]
                    ],
                }
            )
        return [
            Document(
                page_content=documents[r["index"]].page_content,
                metadata={**documents[r["index"]].metadata, "relevance_score": float(r["score"])},
            )
            for r in ranked
        ]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
