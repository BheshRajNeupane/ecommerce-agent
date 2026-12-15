"""RAGAS adapter: builds the RAGAS judge LLM, embeddings and metrics from this project's config.

RAGAS (https://docs.ragas.io) scores a RAG sample {question, retrieved contexts, answer,
reference answer} with LLM-based metrics. Here it is a second opinion next to our own judge
(evals/custom/judge.py): standard, well-documented metric definitions that are comparable across
projects, plus retrieval metrics our judge doesn't have.

    Faithfulness                    answer claims supported by the contexts         (no reference)
    AnswerRelevancy                 answer addresses the question (needs embeddings) (no reference)
    FactualCorrectness              answer claims vs. reference answer (F1)
    ContextPrecisionWithReference   relevant contexts ranked high                   (retrieval)
    ContextRecall                   reference claims covered by the contexts        (retrieval)

Wiring:
    - LLM: route `eval_ragas` (llm/routes.py) through ragas' `llm_factory` with an AsyncAnthropic
      client (RAGAS 0.4 metrics need its instructor-based LLM, not a LangChain wrapper).
    - Embeddings: the service's own TEI server (BGE-M3), wrapped as a ragas embedding.
      Optional: if TEI is unreachable, AnswerRelevancy is skipped and the rest still runs.
    - RAGAS anonymous usage telemetry is disabled (RAGAS_DO_NOT_TRACK).

Install: `pip install -e ".[eval]"` (ragas is an eval-only dependency, never imported by src/).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # before ragas is imported

from ai_service.core.logging import get_logger  # noqa: E402
from ai_service.llm.routes import get_route  # noqa: E402
from ai_service.rag.embeddings import TEIEmbeddings  # noqa: E402
from ai_service.settings import get_settings  # noqa: E402

log = get_logger(__name__)

RAGAS_ROUTE = "eval_ragas"

try:
    from ragas.embeddings import BaseRagasEmbedding
except ImportError:  # ragas not installed: suite reports a clear error instead of import crash
    BaseRagasEmbedding = object  # type: ignore[assignment,misc]


def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True


class TEIRagasEmbeddings(BaseRagasEmbedding):  # type: ignore[misc,valid-type]
    """Our TEI client exposed through ragas' modern embedding interface."""

    def __init__(self, tei: TEIEmbeddings) -> None:
        super().__init__()
        self._tei = tei

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self._tei.embed_query(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await self._tei.aembed_query(text)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return self._tei.embed_documents(texts)

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await self._tei.aembed_documents(texts)


def build_llm() -> Any:
    """RAGAS LLM on the `eval_ragas` route (Anthropic, JSON-mode structured output)."""
    from anthropic import AsyncAnthropic
    from ragas.llms import llm_factory

    settings = get_settings()
    route = get_route(RAGAS_ROUTE)
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    client = AsyncAnthropic(api_key=key, timeout=route.timeout_s, max_retries=route.max_retries)
    kwargs: dict[str, Any] = {"max_tokens": route.max_tokens}
    if route.effort and settings.llm_send_effort:
        kwargs["extra_body"] = {"output_config": {"effort": route.effort}}
    return llm_factory(route.model, provider="anthropic", client=client, **kwargs)


async def build_embeddings() -> TEIRagasEmbeddings | None:
    """TEI-backed embeddings, or None when the embedding server is not reachable."""
    settings = get_settings()
    tei = TEIEmbeddings(
        settings.embed_url, dim=settings.embed_dim, timeout_s=settings.embed_timeout_s
    )
    if not await tei.ping():
        log.warning("ragas_embeddings_unavailable", url=settings.embed_url)
        await tei.aclose()
        return None
    return TEIRagasEmbeddings(tei)


@dataclass(slots=True)
class RagasMetrics:
    """One instance of each metric, shared by all cases of a run (they are stateless)."""

    faithfulness: Any
    factual_correctness: Any
    context_precision: Any
    context_recall: Any
    answer_relevancy: Any | None  # None without embeddings

    @classmethod
    async def create(cls) -> RagasMetrics:
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            FactualCorrectness,
            Faithfulness,
        )

        llm = build_llm()
        embeddings = await build_embeddings()
        return cls(
            faithfulness=Faithfulness(llm=llm),
            factual_correctness=FactualCorrectness(llm=llm),
            context_precision=ContextPrecisionWithReference(llm=llm),
            context_recall=ContextRecall(llm=llm),
            answer_relevancy=AnswerRelevancy(llm=llm, embeddings=embeddings)
            if embeddings
            else None,
        )


def metric_value(result: Any) -> float | None:
    """MetricResult → float in [0, 1]; None for NaN (e.g. an answer with no claims)."""
    value = getattr(result, "value", result)
    if value is None:
        return None
    value = float(value)
    if math.isnan(value):
        return None
    return round(min(max(value, 0.0), 1.0), 4)


async def score_sample(
    metrics: RagasMetrics,
    *,
    question: str,
    answer: str | None,
    contexts: list[str],
    reference: str | None,
    retrieval: bool,
) -> dict[str, float]:
    """Score one sample. Metric names are prefixed `ragas_`.

    - answer metrics only when there is an answer (the system didn't say "not sure");
    - reference metrics only when the case has a reference answer;
    - context metrics only for live retrieval (`retrieval=True`): on fixed dataset contexts
      they would score the dataset, not the system.
    """
    out: dict[str, float | None] = {}
    if answer and contexts:
        out["ragas_faithfulness"] = metric_value(
            await metrics.faithfulness.ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            )
        )
    if answer and metrics.answer_relevancy is not None:
        out["ragas_answer_relevancy"] = metric_value(
            await metrics.answer_relevancy.ascore(user_input=question, response=answer)
        )
    if answer and reference:
        out["ragas_factual_correctness"] = metric_value(
            await metrics.factual_correctness.ascore(response=answer, reference=reference)
        )
    if retrieval and reference:
        if contexts:
            out["ragas_context_precision"] = metric_value(
                await metrics.context_precision.ascore(
                    user_input=question, reference=reference, retrieved_contexts=contexts
                )
            )
            out["ragas_context_recall"] = metric_value(
                await metrics.context_recall.ascore(
                    user_input=question, retrieved_contexts=contexts, reference=reference
                )
            )
        else:  # nothing retrieved for an answerable question: retrieval failed completely
            out["ragas_context_precision"] = 0.0
            out["ragas_context_recall"] = 0.0
    return {k: v for k, v in out.items() if v is not None}
