"""POST /v1/agent/tool-call: simple tool calling (non-streaming, no saved chat history).

    curl -X POST localhost:8100/v1/agent/tool-call -H 'content-type: application/json' \
      -d '{"message":"waterproof trekking shoes under 5000"}'

The client can send earlier turns in `history` to keep context (nothing is stored server-side
yet; that arrives with the LangGraph checkpointer).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ai_service.agents.simple_tool_agent import history_from_dicts, run_tool_agent
from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.core.errors import ForbiddenError
from ai_service.core.flow import flow
from ai_service.settings import get_settings
from ai_service.tools.deps import get_tool_deps
from ai_service.tools.registry import available_tools

router = APIRouter(prefix="/v1/agent", tags=["agent"])


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ToolCallRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


@router.post("/tool-call")
async def tool_call(
    body: ToolCallRequest, ctx: Annotated[RequestContext, Depends(get_ctx)]
) -> dict[str, Any]:
    if ctx.role != "customer":
        raise ForbiddenError("Only the customer assistant is available yet.")
    nest_enabled = get_tool_deps().nest is not None
    tools = available_tools("customer", nest_enabled=nest_enabled)
    flow(
        "route POST /v1/agent/tool-call",
        inp={"message": body.message, "history_turns": len(body.history)},
        out={"tools_offered": [t.name for t in tools], "nest_enabled": nest_enabled},
        next_="agents/simple_tool_agent.py run_tool_agent",
    )
    result = await run_tool_agent(
        body.message,
        ctx,
        tools,
        history=history_from_dicts([t.model_dump() for t in body.history]),
        max_steps=min(get_settings().agent_recursion_limit, 5),
    )
    return asdict(result)
