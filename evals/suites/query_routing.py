"""Query routing: do the free rules send the right queries to the LLM?

needs_llm() decides, per search, whether to pay for query understanding (Haiku).
    under-routing (needs it, rules say no) → budget/intent ignored → WRONG results  (quality bug)
    over-routing  (doesn't need it, rules say yes) → wasted LLM call + latency       (cost bug)
Both are tracked separately because they have different costs.

Ground truth = "does this query contain something keyword search can't use?"
(a budget, a gift/compare intent, a multi-constraint sentence). Not "what the code does".

Also checks query normalisation (normalise + apply_term_map) when `normalised` is given.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.rag.query.rewrite import apply_term_map, normalise
from ai_service.rag.query.understanding import needs_llm
from evals.core import Case, Suite


class QueryRoutingSuite(Suite):
    name = "query_routing"
    dataset = "query_routing.jsonl"
    requires_llm = False
    description = "Rules that decide when a search query needs the LLM (cost vs. quality)."

    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        query = case.input["query"]
        predicted = needs_llm(query)
        expected = bool(case.expected["needs_llm"])
        scores = {
            "routing_accuracy": float(predicted == expected),
            # split by direction: each is 1.0 when that mistake did NOT happen
            "no_under_routing": float(not (expected and not predicted)),
            "no_over_routing": float(not (predicted and not expected)),
        }
        output: dict[str, Any] = {"needs_llm": predicted}
        if "normalised" in case.expected:
            mapped = apply_term_map(normalise(query))
            output["normalised"] = mapped
            scores["term_map_accuracy"] = float(mapped == case.expected["normalised"])
        return output, scores
