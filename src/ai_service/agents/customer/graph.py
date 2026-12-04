"""Customer agent graph.

START → load_memory → input_guard → route_intent → {search|compare|order_help|faq|human}
→ agent ⇄ tools → [propose → approval → commit] → output_guard → END"""

from __future__ import annotations

from typing import Any

def build_customer_graph(checkpointer: Any, store: Any) -> Any:
    """Add nodes/edges, compile with checkpointer + store."""
    raise NotImplementedError

