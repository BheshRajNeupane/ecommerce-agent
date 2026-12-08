"""Process-wide container for long-lived clients (created once in lifespan / worker start).

Current scope = AI-only mode: Qdrant, embedder, reranker, (optional) Nest client.
Postgres / Redis / LangGraph checkpointer + compiled agent graphs are still TODO
(their modules are skeletons); the endpoints that need them are not mounted yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ai_service.core.flow import flow
from ai_service.core.logging import get_logger

log = get_logger(__name__)


@dataclass
class Runtime:
    """Holds qdrant, embedder, reranker, nest client (db/redis/graphs: TODO)."""

    settings: Any
    qdrant: Any
    embedder: Any
    reranker: Any | None
    nest: Any | None

    @classmethod
    async def start(cls, settings: Any) -> Runtime:
        """Create every client and register tool deps."""
        from ai_service.rag.embeddings import HashEmbeddings, TEIEmbeddings
        from ai_service.retrieval.qdrant_client import create_qdrant, ensure_collections
        from ai_service.retrieval.reranker import TEIRerankCompressor
        from ai_service.tools.deps import ToolDeps, set_tool_deps
        from ai_service.tools.nest_client import NestClient

        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        qdrant = create_qdrant(settings.qdrant_url, api_key)

        if settings.embed_provider == "hash":
            embedder: Any = HashEmbeddings(dim=settings.embed_dim)
        else:
            embedder = TEIEmbeddings(settings.embed_url, dim=settings.embed_dim, timeout_s=settings.embed_timeout_s)

        reranker = TEIRerankCompressor(base_url=settings.rerank_url) if settings.rerank_url else None
        nest = NestClient(settings.nest_internal_url, settings.nest_timeout_s) if settings.nest_enabled else None

        await ensure_collections(qdrant, settings.embed_dim)
        rt = cls(settings=settings, qdrant=qdrant, embedder=embedder, reranker=reranker, nest=nest)

        if settings.seed_demo_data:
            from ai_service.dev.seed import seed_demo_data

            await seed_demo_data(qdrant, embedder)

        set_tool_deps(ToolDeps(nest=nest, qdrant=qdrant, embedder=embedder, reranker=reranker))
        flow(
            "Runtime.start",
            inp={"env": settings.env, "qdrant_url": settings.qdrant_url, "embed_provider": settings.embed_provider},
            out={
                "qdrant": type(qdrant).__name__,
                "embedder": type(embedder).__name__,
                "reranker": bool(reranker),
                "nest": bool(nest),
                "llm_provider": settings.llm_provider,
                "dev_skip_auth": settings.dev_skip_auth,
            },
            next_="tools/deps.py set_tool_deps → routes can now use qdrant/embedder",
        )
        return rt

    async def close(self) -> None:
        """Close pools and clients gracefully."""
        for client, method in ((self.embedder, "aclose"), (self.reranker, "aclose"), (self.nest, "close"), (self.qdrant, "close")):
            if client is not None and hasattr(client, method):
                try:
                    await getattr(client, method)()
                except Exception as exc:
                    log.warning("runtime_close_failed", client=type(client).__name__, error=str(exc))

    async def health(self) -> dict[str, bool]:
        """Ping Qdrant + embedder for readiness probe."""
        out: dict[str, bool] = {}
        try:
            await self.qdrant.get_collections()
            out["qdrant"] = True
        except Exception:
            out["qdrant"] = False
        out["embedder"] = await self.embedder.ping()
        s = self.settings
        key = s.groq_api_key if s.llm_provider.lower() == "groq" else s.anthropic_api_key
        out[f"llm_key ({s.llm_provider})"] = bool(key and key.get_secret_value().strip())
        return out


_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    """Return the started Runtime (raises if not started)."""
    if _runtime is None:
        raise RuntimeError("Runtime not started")
    return _runtime


def set_runtime(rt: Runtime | None) -> None:
    """Register the Runtime after startup."""
    global _runtime
    _runtime = rt
