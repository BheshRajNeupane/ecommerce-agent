"""Async engine + session factory (SQLAlchemy/asyncpg)."""

from __future__ import annotations

from typing import Any

class Database:
    """Owns engine and sessionmaker."""

    def __init__(self, url: str, pool_size: int = 10) -> None:
        """Create engine (pool_pre_ping) + async_sessionmaker."""
        raise NotImplementedError

    def session(self) -> Any:
        """Async context manager yielding an AsyncSession."""
        raise NotImplementedError

    async def ping(self) -> bool:
        """SELECT 1."""
        raise NotImplementedError

    async def close(self) -> None:
        """Dispose engine."""
        raise NotImplementedError

