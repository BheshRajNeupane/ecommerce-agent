"""Support tools: policy/FAQ lookup and escalation to a human."""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict, Field

from ai_service.retrieval.vector_search import search
from ai_service.tools.base import ctx_from_config, nest_call
from ai_service.tools.deps import get_tool_deps

_MIN_SCORE = 0.45  # below this, chunks are usually unrelated; tune with the FAQ eval set


class FaqArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(max_length=300, description="The shopper's policy question")


class TicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: str = Field(max_length=120, description="Short subject line")
    summary: str = Field(max_length=1000, description="What the shopper needs and what was already tried")


@tool("faq_lookup", args_schema=FaqArgs)
async def faq_lookup(question: str, config: RunnableConfig) -> list[dict[str, Any]]:
    """Look up store policies and help articles: returns, refunds, shipping, payment methods,
    warranty, account help. Returns relevant passages with their source titles. Answer only
    from these passages."""
    ctx_from_config(config)
    deps = get_tool_deps()
    # Reads the Qdrant "documents" collection. When LlamaIndex ingestion lands (roadmap phase 3),
    # switch to llamaindex.query_engine.retrieve_policy_chunks (its payload format differs).
    vector = await deps.embedder.aembed_query(question)
    hits = await search(deps.qdrant, "documents", vector, limit=5, score_threshold=_MIN_SCORE)
    if not hits:
        raise ToolException("No help article covers this. Offer to create a support ticket.")
    return [
        {"title": h["payload"].get("title"), "source": h["payload"].get("source"), "text": h["payload"].get("text")}
        for h in hits
    ]


@tool("create_support_ticket", args_schema=TicketArgs)
async def create_support_ticket(subject: str, summary: str, config: RunnableConfig) -> dict[str, Any]:
    """Create a support ticket so a human agent follows up. Use when the shopper asks for a
    person, or when you cannot solve the problem with the other tools."""
    ctx = ctx_from_config(config)
    data = await nest_call(
        get_tool_deps().nest.post("/internal-ai/tickets", ctx, json={"subject": subject, "summary": summary, "channel": "ai_chat"})
    )
    return {"ticket_id": data.get("ticketId"), "status": "created"}
