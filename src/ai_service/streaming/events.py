"""SSE event builders (contract with React @repo/ai-ui)."""

from __future__ import annotations

from typing import Any

def meta_event(thread_id: str, message_id: str) -> dict[str, Any]:
    """First event."""
    raise NotImplementedError

def token_event(text: str) -> dict[str, Any]:
    """Streamed text."""
    raise NotImplementedError

def tool_event(name: str) -> dict[str, Any]:
    """'Searching products…' indicator."""
    raise NotImplementedError

def ui_event(event_type: str, data: dict[str, Any]) -> dict[str, Any]:
    """products | compare | confirm."""
    raise NotImplementedError

def error_event(code: str, message: str) -> dict[str, Any]:
    """Error."""
    raise NotImplementedError

def done_event(message_id: str) -> dict[str, Any]:
    """Last event."""
    raise NotImplementedError

