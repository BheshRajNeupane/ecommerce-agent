"""Exact-match answer cache (FAQ/policy only)."""

from __future__ import annotations

from typing import Any

def make_key(route: str, question: str, locale: str, prompt_version: str) -> str:
    """Normalise + hash."""
    raise NotImplementedError

async def get_cached_answer(redis: Any, key: str) -> dict[str, Any] | None:
    """Read."""
    raise NotImplementedError

async def set_cached_answer(redis: Any, key: str, answer: dict[str, Any], ttl_s: int = 86400) -> None:
    """Write."""
    raise NotImplementedError

async def invalidate_prefix(redis: Any, prefix: str) -> int:
    """On CMS/FAQ update."""
    raise NotImplementedError

