"""Embeddings from a Hugging Face Text Embeddings Inference (TEI) server running BGE-M3.

Implements LangChain's `Embeddings` interface, so it plugs into any LangChain
vector store or retriever, and also gives async methods for our own code.
"""

from collections.abc import Sequence

import httpx
from langchain_core.embeddings import Embeddings
from ai_service.core.flow import flow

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
        flow(f"TEI embed POST {self.base_url}/embed", inp=texts, out=out[0] if out else None,
             note=f"{len(out)} vector(s)", next_="Qdrant search / upsert")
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


class HashEmbeddings(Embeddings):
    """OFFLINE fake embedder for testing the AI module without the TEI/BGE-M3 docker container.

    Words + character trigrams are hashed into a fixed-size vector and L2-normalised, so texts
    that share words/sub-words get similar vectors. NOT semantic (no "shoes" ≈ "sneakers"),
    but good enough to see the whole pipeline work. Enable with EMBED_PROVIDER=hash.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.base_url = "hash://local"

    def _vector(self, text: str) -> list[float]:
        import hashlib
        import math
        import re

        vec = [0.0] * self.dim
        words = re.findall(r"\w+", text.lower())
        features = list(words)
        for w in words:
            padded = f"#{w}#"
            features.extend(padded[i : i + 3] for i in range(len(padded) - 2))
        for f in features:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            weight = 2.0 if len(f) > 3 else 1.0  # whole words count more than trigrams
            vec[h % self.dim] += weight if (h >> 63) == 0 else -weight
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        out = self.embed_documents(texts)
        flow("HashEmbeddings (offline fake embedder)", inp=texts, out=out[0] if out else None,
             note=f"{len(out)} vector(s)", next_="Qdrant search / upsert")
        return out

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed_documents([text]))[0]

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None
