"""Tracing callbacks."""

from __future__ import annotations

from typing import Any

def langfuse_handler(ctx: Any, thread_id: str) -> Any | None:
    """Langfuse LangChain CallbackHandler if keys set."""
    raise NotImplementedError

def callbacks_for(ctx: Any, route: str, thread_id: str, message_id: str) -> list[Any]:
    """Ledger + audit + Langfuse."""
    raise NotImplementedError

