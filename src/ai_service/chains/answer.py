"""Grounded answer chain."""

from functools import lru_cache
from typing import Any

from langchain_core.runnables import Runnable

from ai_service.chains.common import PARSE_ERRORS, prompt
from ai_service.llm.models import get_structured_model
from ai_service.schemas.rag import RagAnswer


@lru_cache
def rag_answer_chain() -> Runnable[dict[str, Any], RagAnswer]:
    """{"context": numbered sources, "question": str} → RagAnswer.

    No fallback on purpose: if answering fails, the caller should show an error / offer
    support rather than an invented answer.
    """
    model = get_structured_model("rag_answer", RagAnswer).with_retry(
        retry_if_exception_type=PARSE_ERRORS, stop_after_attempt=2
    )
    return prompt("rag_answer", "Sources:\n{context}\n\nQuestion: {question}", cache=True) | model
