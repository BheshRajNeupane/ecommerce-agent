"""Shared clients the tools need, set once at startup (Runtime.start or a test fixture).

Why not pass clients through config["configurable"]? LangGraph can copy configurable values
into checkpoint metadata; keeping clients out of config keeps checkpoints small and clean.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ToolDeps:
    nest: Any  # NestClient
    qdrant: Any  # AsyncQdrantClient
    embedder: Any  # TEIEmbeddings
    redis: Any | None = None
    reranker: Any | None = None  # TEIRerankCompressor; None = skip reranking


_deps: ToolDeps | None = None


def set_tool_deps(deps: ToolDeps) -> None:
    global _deps
    _deps = deps


def get_tool_deps() -> ToolDeps:
    if _deps is None:
        raise RuntimeError("Tool dependencies not initialised. Call set_tool_deps() at startup.")
    return _deps
