"""Feedback DTOs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

class FeedbackIn(BaseModel):
    """Thumbs + reason."""

    rating: Literal[-1, 1]
    reason: str | None = None
    comment: str | None = None


