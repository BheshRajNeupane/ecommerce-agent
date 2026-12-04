"""Similar-question cache in Qdrant (FAQ only)."""

from __future__ import annotations

from typing import Any

async def lookup(question_vector: list[float], threshold: float = 0.95) -> dict[str, Any] | None:
    """Nearest cached Q ≥ threshold."""
    raise NotImplementedError

async def store(question: str, question_vector: list[float], answer: dict[str, Any]) -> None:
    """Save Q/A."""
    raise NotImplementedError

