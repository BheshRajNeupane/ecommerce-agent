"""Grounded answer generation with citations.

Retrieved chunks are numbered [1]..[n] in the user message; the model returns which
numbers it used. Untrusted sources (reviews, vendor text) are wrapped in tags.
"""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.chains.answer import rag_answer_chain
from ai_service.core.flow import flow
from ai_service.schemas.rag import RagAnswer
from ai_service.security.redaction import wrap_untrusted

__all__ = ["NOT_SURE", "RagAnswer", "build_context", "format_citations", "synthesize_answer"]

UNTRUSTED_KINDS = {"review", "vendor"}
NOT_SURE = "I'm not sure about that. You can contact our support team for help."


def build_context(chunks: list[dict[str, Any]], max_chars: int = 8000) -> str:
    """chunks: [{"text", "title", "source", "kind"}]. Dedupe, number, cap total size."""
    seen: set[str] = set()
    parts: list[str] = []
    used = 0
    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        number = len(parts) + 1
        body = wrap_untrusted(text, str(chunk.get("kind"))) if chunk.get("kind") in UNTRUSTED_KINDS else text
        block = f"[{number}] {chunk.get('title') or chunk.get('source') or 'source'}\n{body}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def format_citations(chunks: list[dict[str, Any]], numbers: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in sorted(set(numbers)):
        if 1 <= n <= len(chunks):
            c = chunks[n - 1]
            out.append({"n": n, "title": c.get("title"), "source": c.get("source")})
    return out


async def synthesize_answer(
    question: str, chunks: list[dict[str, Any]], config: RunnableConfig | None = None
) -> dict[str, Any]:
    if not chunks:  # nothing retrieved → don't pay for an LLM call to say "not sure"
        return {"answer": NOT_SURE, "citations": [], "confident": False}

    context = build_context(chunks)
    flow("synthesize_answer", inp={"question": question, "context": context},
         next_="chains/answer.py rag_answer_chain → LLM (strong model)")
    result: RagAnswer = await rag_answer_chain().ainvoke(
        {"context": context, "question": question}, config=config
    )
    flow("rag_answer_chain result", out=result, next_="format citations → caller")
    if not result.confident:
        return {"answer": result.answer or NOT_SURE, "citations": [], "confident": False}
    return {
        "answer": result.answer,
        "citations": format_citations(chunks, result.citations),
        "confident": True,
    }
