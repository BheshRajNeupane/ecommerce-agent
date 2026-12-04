"""Role → compiled graph."""

from __future__ import annotations

from typing import Any

def build_all_graphs(checkpointer: Any, store: Any) -> dict[str, Any]:
    """Compile customer/vendor/admin graphs once at startup."""
    raise NotImplementedError

def graph_for_role(role: str) -> Any:
    """Return compiled graph for ctx.role."""
    raise NotImplementedError

