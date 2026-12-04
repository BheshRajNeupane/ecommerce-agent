"""Admin tools (read-only)."""

from __future__ import annotations

from typing import Any

async def run_readonly_report(report_name: str, params: dict[str, Any], config: Any) -> dict[str, Any]:
    """Allow-listed reports only."""
    raise NotImplementedError

async def get_moderation_queue(config: Any, limit: int = 20) -> list[dict[str, Any]]:
    """Flagged listings."""
    raise NotImplementedError

