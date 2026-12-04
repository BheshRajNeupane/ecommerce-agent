"""Process-wide container for long-lived clients (created once in lifespan / worker start)."""

from __future__ import annotations

from typing import Any

class Runtime:
    """Holds db, redis, qdrant, embedder, nest client, llm models, checkpointer, store, compiled graphs."""

    @classmethod
    async def start(cls, settings: Any) -> Runtime:
        """Create every client and compile agent graphs."""
        raise NotImplementedError

    async def close(self) -> None:
        """Close pools and clients gracefully."""
        raise NotImplementedError

    async def health(self) -> dict[str, bool]:
        """Ping Postgres, Redis, Qdrant, embedder for readiness probe."""
        raise NotImplementedError

def get_runtime() -> Runtime:
    """Return the started Runtime (raises if not started)."""
    raise NotImplementedError

def set_runtime(rt: Runtime) -> None:
    """Register the Runtime after startup."""
    raise NotImplementedError

