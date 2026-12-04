"""Post-session memory extraction (runs in worker)."""

from __future__ import annotations

from typing import Any

async def extract_memories(transcript: list[dict[str, Any]]) -> dict[str, Any]:
    """Haiku → {facts, summary}; no PII/payment data."""
    raise NotImplementedError

