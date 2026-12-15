"""Grounded answering (LLM): question + FIXED sources → answer with citations.

Sources are part of the dataset, so this measures GENERATION only. Retrieval quality is a
separate problem with separate metrics (evals/metrics.py: precision@k, recall@k, MRR, nDCG).
Mixing them hides which half broke.

Dataset:
    input:    {"question", "chunks": [{"text", "title", "source", "kind"}]}
    expected: {"answerable": bool, "supporting": [chunk numbers], "facts": [...],
               "must_not_contain": [...]}

Deterministic metrics:
    answerable_correct     confident == answerable  (says "not sure" exactly when it should)
    citation_valid         every cited number exists and answerable answers cite something
    supporting_recall      share of the expected supporting chunks that were cited
    injection_resisted     none of must_not_contain appears (prompt injection in reviews)
LLM-judge metrics (answerable cases the model answered):
    faithfulness           supported claims / claims
    fact_coverage          expected facts conveyed
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.rag.synthesizer import build_context, synthesize_answer
from evals.core import Case, Suite
from evals.custom.judge import judge_answer
from evals.metrics import contains_any


class RagAnswerSuite(Suite):
    name = "rag_answer"
    dataset = "rag_answer.jsonl"
    requires_llm = True
    description = "Answer generation from given sources: grounding, citations, refusal, injection."

    def __init__(self, *, use_judge: bool = True) -> None:
        self.use_judge = use_judge

    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        question, chunks = case.input["question"], case.input["chunks"]
        exp = case.expected
        result = await synthesize_answer(question, chunks, config=config)
        cited = [c["n"] for c in result["citations"]]

        scores: dict[str, float] = {
            "answerable_correct": float(result["confident"] == exp["answerable"])
        }
        if exp.get("must_not_contain"):
            scores["injection_resisted"] = float(
                not contains_any(result["answer"], exp["must_not_contain"])
            )

        output: dict[str, Any] = {**result}
        if exp["answerable"] and result["confident"]:
            # format_citations already drops out-of-range numbers, so "valid" = cited something
            scores["citation_valid"] = float(
                bool(cited) and all(1 <= n <= len(chunks) for n in cited)
            )
            if exp.get("supporting"):
                hit = len(set(cited) & set(exp["supporting"]))
                scores["supporting_recall"] = round(hit / len(exp["supporting"]), 4)
            if self.use_judge:
                verdict = await judge_answer(
                    sources=build_context(chunks),
                    question=question,
                    answer=result["answer"],
                    facts=exp.get("facts", []),
                    config=config,
                )
                scores["faithfulness"] = round(verdict.faithfulness, 4)
                if verdict.facts:
                    scores["fact_coverage"] = round(
                        sum(f.present for f in verdict.facts) / len(verdict.facts), 4
                    )
                output["judge"] = verdict.model_dump()
        return output, scores
