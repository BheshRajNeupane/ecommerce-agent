"""Thread/message DTOs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

class ThreadOut(BaseModel):
    """Thread summary."""

    id: str
    title: str | None
    status: str
    message_count: int
    last_message_at: datetime | None


class ThreadList(BaseModel):
    """Paged threads."""

    items: list[ThreadOut]
    next_cursor: str | None = None


class MessageOut(BaseModel):
    """One stored message."""

    id: str
    seq: int
    role: str
    content: str
    blocks: list[dict[str, Any]] = []
    created_at: datetime


class RenameThread(BaseModel):
    """PATCH body."""

    title: str


