"""Nodes reused by every graph."""

from __future__ import annotations

from typing import Any

async def load_memory_node(state: Any, config: Any, store: Any) -> dict[str, Any]:
    """Load profile + recent episodes into state."""
    raise NotImplementedError

async def input_guard_node(state: Any, config: Any) -> dict[str, Any]:
    """Redact PII, length cap, injection checks."""
    raise NotImplementedError

async def output_guard_node(state: Any, config: Any) -> dict[str, Any]:
    """Strip prices/IDs not from tools, validate blocks."""
    raise NotImplementedError

async def fallback_node(state: Any, config: Any) -> dict[str, Any]:
    """Polite failure + 'talk to human' option."""
    raise NotImplementedError

