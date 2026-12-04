"""Customer specialist nodes."""

from __future__ import annotations

from typing import Any

async def shopping_agent_node(state: Any, config: Any) -> dict[str, Any]:
    """ChatAnthropic.bind_tools(search tools) ReAct step."""
    raise NotImplementedError

async def order_help_agent_node(state: Any, config: Any) -> dict[str, Any]:
    """ReAct step with order tools."""
    raise NotImplementedError

async def faq_node(state: Any, config: Any) -> dict[str, Any]:
    """Policy RAG answer with citations."""
    raise NotImplementedError

def should_continue(state: Any) -> str:
    """tools | propose | output_guard."""
    raise NotImplementedError

