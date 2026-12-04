"""LangGraph Store namespaces."""

from __future__ import annotations

from typing import Any

def user_profile_ns(user_id: str) -> tuple[str, ...]:
    """('user', id, 'profile')."""
    raise NotImplementedError

def user_episodes_ns(user_id: str) -> tuple[str, ...]:
    """('user', id, 'episodes')."""
    raise NotImplementedError

def vendor_notes_ns(vendor_id: str) -> tuple[str, ...]:
    """('vendor', id, 'notes')."""
    raise NotImplementedError

