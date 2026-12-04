"""Query engines exposed to LangChain tools."""

from __future__ import annotations

from typing import Any

def build_retriever(index: Any, top_k: int = 6, filters: dict[str, Any] | None = None) -> Any:
    """index.as_retriever with metadata filters."""
    raise NotImplementedError

async def retrieve_policy_chunks(question: str, locale: str | None = None) -> list[dict[str, Any]]:
    """Nodes → dicts {text, source, score} for faq_lookup tool."""
    raise NotImplementedError

