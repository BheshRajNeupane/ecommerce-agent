"""LangGraph persistence (Postgres)."""

from __future__ import annotations

from typing import Any

async def create_pg_pool(url: str, size: int) -> Any:
    """psycopg AsyncConnectionPool (autocommit, dict_row)."""
    raise NotImplementedError

def create_checkpointer(pool: Any) -> Any:
    """AsyncPostgresSaver — short-term memory per thread."""
    raise NotImplementedError

def create_store(pool: Any) -> Any:
    """AsyncPostgresStore — long-term memory across threads."""
    raise NotImplementedError

