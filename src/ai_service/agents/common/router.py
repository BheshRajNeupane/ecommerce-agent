"""Intent routing: rules first, LLM second."""

from __future__ import annotations

from typing import Any

def rule_based_intent(text: str) -> str | None:
    """Regex/keyword match for obvious intents (track order, refund...)."""
    raise NotImplementedError

async def llm_intent(text: str) -> str:
    """Haiku structured output → intent label."""
    raise NotImplementedError

async def route_intent_node(state: Any, config: Any) -> dict[str, Any]:
    """Set state.intent."""
    raise NotImplementedError

def next_node_for_intent(state: Any) -> str:
    """Conditional edge: search | compare | order_help | faq | human."""
    raise NotImplementedError

