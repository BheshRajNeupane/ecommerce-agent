"""POST /v1/rag/ask — answer FAQ/policy/review questions from Qdrant with citations."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.core.flow import flow
from ai_service.rag.pipeline import answer_question
from ai_service.tools.deps import get_tool_deps

router = APIRouter(prefix="/v1/rag", tags=["rag"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    product_id: str | None = Field(default=None, description="Needed for review questions")
    locale: str | None = None


@router.post("/ask")
async def ask(body: AskRequest, ctx: RequestContext = Depends(get_ctx)) -> dict[str, Any]:
    flow("route POST /v1/rag/ask", inp=body, next_="rag/pipeline.py answer_question")
    result = await answer_question(body.question, get_tool_deps(), product_id=body.product_id, locale=body.locale)
    flow("route POST /v1/rag/ask response", out=result, next_="JSON → caller")
    return result
