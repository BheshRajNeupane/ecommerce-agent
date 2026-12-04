"""Chat history endpoints."""

from __future__ import annotations

from typing import Any

async def list_threads(ctx: Any = None, limit: int = 20, before: str | None = None) -> Any:
    """GET /v1/threads — user's threads, newest first, cursor paging."""
    raise NotImplementedError

async def get_thread(thread_id: str, ctx: Any = None) -> Any:
    """GET /v1/threads/{id}."""
    raise NotImplementedError

async def list_messages(thread_id: str, ctx: Any = None, after_seq: int = 0, limit: int = 50) -> Any:
    """GET /v1/threads/{id}/messages."""
    raise NotImplementedError

async def rename_thread(thread_id: str, body: Any, ctx: Any = None) -> Any:
    """PATCH /v1/threads/{id} — title."""
    raise NotImplementedError

async def archive_thread(thread_id: str, ctx: Any = None) -> Any:
    """POST /v1/threads/{id}/archive."""
    raise NotImplementedError

async def delete_thread(thread_id: str, ctx: Any = None) -> None:
    """DELETE /v1/threads/{id} — soft delete + purge checkpoints."""
    raise NotImplementedError

