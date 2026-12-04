"""Long-term memory read/write (LangGraph Store)."""

from __future__ import annotations

from typing import Any

async def get_profile(store: Any, user_id: str) -> dict[str, Any]:
    """Semantic facts: size, budget, language."""
    raise NotImplementedError

async def upsert_profile(store: Any, user_id: str, facts: dict[str, Any]) -> None:
    """Merge facts."""
    raise NotImplementedError

async def recent_episodes(store: Any, user_id: str, limit: int = 3) -> list[dict[str, Any]]:
    """Past session summaries."""
    raise NotImplementedError

async def add_episode(store: Any, user_id: str, summary: dict[str, Any]) -> None:
    """Save session summary."""
    raise NotImplementedError

async def forget_user(store: Any, user_id: str) -> None:
    """Delete all memory (user request)."""
    raise NotImplementedError

