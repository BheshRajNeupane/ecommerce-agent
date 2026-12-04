"""Queue ai-summarize-reviews (nightly batch)."""

from __future__ import annotations

from typing import Any

async def handle_summarize_reviews(job: Any, token: str) -> str:
    """Collect changed products → Message Batch → store summaries."""
    raise NotImplementedError

