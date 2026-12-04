"""Shared graph state."""

from __future__ import annotations

from typing import Any

class BaseAgentState:  # (MessagesState)
    """messages + intent, goal, sources, retrieved_docs, pending_action, profile."""
