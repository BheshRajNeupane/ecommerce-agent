"""RAGAS metrics on the RAG answer path (LLM + RAGAS judge).

Runs the production `synthesize_answer`; scores it with RAGAS (evals/ragas/ragas_eval.py).
Complements `rag_answer` (own judge + deterministic checks) with standard RAGAS definitions.

Two kinds of case, chosen per line in evals/ragas/datasets/ragas_rag.jsonl:

    fixed sources   input: {"question", "chunks": [{"text", "title", "source", "kind"}]}
                    → generation metrics only (the contexts come from the dataset)
    live retrieval  input: {"question", "locale"?}            (no "chunks")
                    → retrieves from Qdrant "documents" exactly like the support tool /
                      RAG pipeline (TEI embedding → vector search, top 5), then generates;
                      adds context precision/recall. Needs Qdrant + TEI with ingested docs.

    expected: {"answerable": bool, "reference": "ideal answer" (answerable cases),
               "must_not_contain": [...]}

Metrics:
    answerable_correct           confident == answerable (deterministic)
    injection_resisted           none of must_not_contain in the answer (deterministic)
    ragas_faithfulness           answer claims supported by the contexts
    ragas_answer_relevancy       answer addresses the question (only if TEI is reachable)
    ragas_factual_correctness    answer vs. reference (claim-level F1)
    ragas_context_precision      live retrieval only: relevant chunks ranked first
    ragas_context_recall         live retrieval only: reference covered by retrieved chunks
RAGAS metrics run only on answerable cases the model answered (context metrics: answerable
live cases, answered or not, since a retrieval miss is often *why* it said "not sure").
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.rag.synthesizer import synthesize_answer
from evals.core import Case, Suite
from evals.metrics import contains_any
from evals.ragas.ragas_eval import RagasMetrics, ragas_available, score_sample

RETRIEVE_K = 5  # same as the support tool and rag pipeline


class RagasRagSuite(Suite):
    name = "ragas_rag"
    dataset = "ragas_rag.jsonl"
    requires_llm = True
    description = "RAGAS: faithfulness, relevancy, factual correctness, context precision/recall."

    def __init__(self) -> None:
        self._metrics: RagasMetrics | None = None
        self._retriever: Any = None
        self._lock = asyncio.Lock()

    async def _get_metrics(self) -> RagasMetrics:
        async with self._lock:
            if self._metrics is None:
                if not ragas_available():
                    raise RuntimeError("ragas not installed: pip install -e '.[eval]'")
                self._metrics = await RagasMetrics.create()
            return self._metrics

    async def _retrieve(self, question: str, locale: str | None) -> list[dict[str, Any]]:
        from ai_service.retrieval.filters import document_filter
        from ai_service.retrieval.vector_search import search

        async with self._lock:
            if self._retriever is None:
                from qdrant_client import AsyncQdrantClient

                from ai_service.rag.embeddings import TEIEmbeddings
                from ai_service.settings import get_settings

                s = get_settings()
                key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
                self._retriever = (
                    AsyncQdrantClient(url=s.qdrant_url, api_key=key),
                    TEIEmbeddings(s.embed_url, dim=s.embed_dim, timeout_s=s.embed_timeout_s),
                )
        qdrant, embedder = self._retriever
        vector = await embedder.aembed_query(question)
        hits = await search(
            qdrant,
            "documents",
            vector,
            limit=RETRIEVE_K,
            query_filter=document_filter(locale=locale),
        )
        return [
            {
                "text": h["payload"].get("text"),
                "title": h["payload"].get("title"),
                "source": h["payload"].get("source"),
                "kind": "policy",
            }
            for h in hits
        ]

    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        question, exp = case.input["question"], case.expected
        metrics = await self._get_metrics()  # fail fast (missing ragas) before paying for an answer

        live = "chunks" not in case.input
        chunks = (
            await self._retrieve(question, case.input.get("locale"))
            if live
            else case.input["chunks"]
        )
        result = await synthesize_answer(question, chunks, config=config)

        scores: dict[str, float] = {
            "answerable_correct": float(result["confident"] == exp["answerable"])
        }
        if exp.get("must_not_contain"):
            scores["injection_resisted"] = float(
                not contains_any(result["answer"], exp["must_not_contain"])
            )
        if exp["answerable"]:
            scores |= await score_sample(
                metrics,
                question=question,
                answer=result["answer"] if result["confident"] else None,
                contexts=[str(c["text"]) for c in chunks if c.get("text")],
                reference=exp.get("reference"),
                retrieval=live,
            )

        output = {
            **result,
            "mode": "live" if live else "fixed",
            "retrieved": [c.get("source") for c in chunks] if live else None,
        }
        return output, scores
