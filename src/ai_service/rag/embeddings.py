"""Embeddings from a Hugging Face Text Embeddings Inference (TEI) server running BGE-M3.

Implements LangChain's `Embeddings` interface, so it plugs into any LangChain
vector store or retriever, and also gives async methods for our own code.
"""

from collections.abc import Sequence

import httpx
from langchain_core.embeddings import Embeddings

_BATCH = 32  # TEI default max batch; keeps request size bounded


class TEIEmbeddings(Embeddings):
    def __init__(self, base_url: str, dim: int = 1024, timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self._sync = httpx.Client(base_url=self.base_url, timeout=timeout_s)
        self._async = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    # ---- request helpers ----
    @staticmethod
    def _payload(texts: Sequence[str]) -> dict[str, object]:
        # normalize=True → unit vectors, so cosine == dot product in Qdrant
        return {"inputs": list(texts), "normalize": True, "truncate": True}

    def _check(self, vectors: list[list[float]], expected: int) -> list[list[float]]:
        if len(vectors) != expected:
            raise ValueError(f"TEI returned {len(vectors)} vectors for {expected} inputs")
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"TEI vector dim {len(vectors[0])} != configured {self.dim}")
        return vectors


    # ---- LangChain sync interface ----
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            batch = texts[i : i + _BATCH]
            resp = self._sync.post("/embed", json=self._payload(batch))
            resp.raise_for_status()
            out.extend(self._check(resp.json(), len(batch)))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # ---- async interface (use these in FastAPI / LangGraph) ----
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            batch = texts[i : i + _BATCH]
            resp = await self._async.post("/embed", json=self._payload(batch))
            resp.raise_for_status()
            out.extend(self._check(resp.json(), len(batch)))
        return out

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed_documents([text]))[0]

    async def ping(self) -> bool:
        try:
            resp = await self._async.get("/health")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._async.aclose()
        self._sync.close()


# Backwards-compatible name used in the skeleton/docs
Embedder = TEIEmbeddings
