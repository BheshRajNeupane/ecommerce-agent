"""Human-in-the-loop approval."""

from __future__ import annotations

from typing import Any

async def propose_action_node(state: Any, config: Any) -> dict[str, Any]:
    """Call Nest prepare-* → actionId + summary; emit confirm event."""
    raise NotImplementedError

async def approval_node(state: Any, config: Any) -> dict[str, Any]:
    """interrupt() until user approves/rejects."""
    raise NotImplementedError

async def commit_action_node(state: Any, config: Any) -> dict[str, Any]:
    """Call Nest commit with actionId (idempotent)."""
    raise NotImplementedError

