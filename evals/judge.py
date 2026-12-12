"""LLM-as-a-judge for grounded answers.

Used only where a deterministic check can't decide ("does the answer say the same thing
as this fact?", "is every claim supported by the sources?"). Everything else in the
suites is plain code.

Known limits (keep in mind when reading scores):
    - The judge is an LLM: run-to-run noise exists. Gate on suite averages, not single cases.
    - Same model family as the generator → possible self-preference bias. Spot-check
      judge verdicts by hand (Langfuse annotation queues) before trusting a new threshold.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, Field

from ai_service.chains.common import PARSE_ERRORS
from ai_service.llm.models import get_structured_model

_PROMPT = (Path(__file__).parent / "prompts" / "rag_judge.md").read_text()
_HUMAN = (
    "SOURCES:\n{sources}\n\nQUESTION: {question}\n\nANSWER: {answer}\n\nEXPECTED FACTS:\n{facts}"
)


class FactCheck(BaseModel):
    fact: str
    present: bool = Field(description="True if the answer conveys this fact")


class JudgeVerdict(BaseModel):
    unsupported_claims: list[str] = Field(
        default_factory=list, description="Claims in the answer that the sources do not support"
    )
    faithfulness: float = Field(ge=0, le=1, description="Supported claims / total claims")
    facts: list[FactCheck] = Field(default_factory=list)


@lru_cache
def judge_chain() -> Runnable[dict[str, Any], JudgeVerdict]:
    model = get_structured_model("eval_judge", JudgeVerdict).with_retry(
        retry_if_exception_type=PARSE_ERRORS, stop_after_attempt=2
    )
    template = ChatPromptTemplate.from_messages([SystemMessage(content=_PROMPT), ("human", _HUMAN)])
    return template | model


async def judge_answer(
    *,
    sources: str,
    question: str,
    answer: str,
    facts: list[str],
    config: RunnableConfig | None = None,
) -> JudgeVerdict:
    facts_text = "\n".join(f"- {f}" for f in facts) or "(none)"
    return await judge_chain().ainvoke(
        {"sources": sources, "question": question, "answer": answer, "facts": facts_text},
        config={**(config or {}), "run_name": "eval_judge"},
    )
