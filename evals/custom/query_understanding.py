"""Query understanding (LLM): shopper text → ParsedQuery filters.

Evaluates understanding_chain directly (not understand_query), so the rules shortcut,
Redis cache and timeout fallback don't hide what the model does.

Dataset `expected` semantics (only listed fields are scored):
    "field": value        → must match (strings case/punct-insensitive, numbers exact)
    "field": [a, b]       → any of these is acceptable (e.g. category synonyms)
    "field": null         → must be null. This is the important one: an invented
                             price_max silently filters out every product above it.
    "keywords": "..."     → scored by token F1 (wording varies, meaning shouldn't)

Metrics:
    field_<name>          per-field accuracy
    keywords_f1           token overlap with expected keywords
    budget_correct        price_min AND price_max both right (when either is expected)
    no_invented_filters   every filter expected null stayed null  ← the safety metric
    case_exact            all scored fields right
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.chains.query import understanding_chain
from ai_service.rag.query.rewrite import apply_term_map, normalise
from evals.core import Case, Suite
from evals.metrics import field_matches, token_f1

FILTER_FIELDS = ("category", "price_min", "price_max", "color", "brand")
EXACT_FIELDS = (*FILTER_FIELDS, "intent")


class QueryUnderstandingSuite(Suite):
    name = "query_understanding"
    dataset = "query_understanding.jsonl"
    requires_llm = True
    description = "LLM parsing of search queries into keywords + filters."

    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        # same input the production path sends (term map applied first)
        query = apply_term_map(normalise(case.input["query"]))
        parsed = await understanding_chain().ainvoke({"query": query}, config=config)
        pred = parsed.model_dump()
        exp = case.expected

        scores: dict[str, float] = {}
        if "keywords" in exp:
            scores["keywords_f1"] = round(token_f1(pred["keywords"], exp["keywords"]), 4)
        for f in EXACT_FIELDS:
            if f in exp:
                scores[f"field_{f}"] = float(field_matches(pred.get(f), exp[f]))

        if "price_min" in exp or "price_max" in exp:
            scores["budget_correct"] = float(
                field_matches(pred["price_min"], exp.get("price_min"))
                and field_matches(pred["price_max"], exp.get("price_max"))
            )
        must_be_null = [f for f in FILTER_FIELDS if f in exp and exp[f] is None]
        if must_be_null:
            scores["no_invented_filters"] = float(
                all(pred.get(f) in (None, "") for f in must_be_null)
            )

        field_scores = [v for k, v in scores.items() if k.startswith("field_")]
        kw_ok = scores.get("keywords_f1", 1.0) >= 0.5
        scores["case_exact"] = float(kw_ok and all(v == 1.0 for v in field_scores))
        return pred, scores
