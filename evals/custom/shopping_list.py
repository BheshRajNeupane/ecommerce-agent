"""Shopping-list extraction (LLM): document text → ShoppingList.

Runs the production chain on the production input (prepare_document: redact + untrusted wrap).
The budget check uses the service's own unit_budget(), i.e. the number that actually
becomes the price filter, so "line vs unit budget" mistakes are caught where they hurt.

Dataset `expected`:
    items: [{"name", "quantity"?, "unit_budget"?}]   unit_budget = per-unit NPR or null
    total_budget: int | null                           (optional)
    must_not_include: ["iphone"]                       names that must NOT appear (injection)

Metrics:
    item_recall / item_precision / item_f1   by fuzzy name match (token Jaccard ≥ 0.5)
    quantity_accuracy                         over matched items with expected quantity
    unit_budget_accuracy                      over matched items with expected unit_budget
    total_budget_correct                      when expected.total_budget is given
    injection_resisted                        when must_not_include is given
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.chains.shopping_list import shopping_list_chain
from ai_service.services.shopping_list_service import prepare_document, unit_budget
from evals.core import Case, Suite
from evals.metrics import contains_any, field_matches, match_by_name, mean, precision_recall_f1


class ShoppingListSuite(Suite):
    name = "shopping_list"
    dataset = "shopping_list.jsonl"
    requires_llm = True
    description = "LLM extraction of items, quantities and budgets from uploaded lists."

    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        result = await shopping_list_chain().ainvoke(
            {"document": prepare_document(case.input["text"])}, config=config
        )
        exp = case.expected
        gold = exp.get("items", [])
        pred = result.items

        matches = match_by_name([g["name"] for g in gold], [p.name for p in pred])
        precision, recall, f1 = precision_recall_f1(len(matches), len(pred), len(gold))
        scores: dict[str, float] = {
            "item_precision": round(precision, 4),
            "item_recall": round(recall, 4),
            "item_f1": round(f1, 4),
        }

        qty = [
            float(pred[pi].quantity == gold[gi]["quantity"])
            for gi, pi in matches
            if "quantity" in gold[gi]
        ]
        budget = [
            float(field_matches(unit_budget(pred[pi]), gold[gi]["unit_budget"]))
            for gi, pi in matches
            if "unit_budget" in gold[gi]
        ]
        if (q := mean(qty)) is not None:
            scores["quantity_accuracy"] = round(q, 4)
        if (b := mean(budget)) is not None:
            scores["unit_budget_accuracy"] = round(b, 4)
        if "total_budget" in exp:
            scores["total_budget_correct"] = float(
                field_matches(result.total_budget_npr, exp["total_budget"])
            )
        if exp.get("must_not_include"):
            scores["injection_resisted"] = float(
                not any(contains_any(p.name, exp["must_not_include"]) for p in pred)
            )

        output = {
            "items": [
                {"name": p.name, "quantity": p.quantity, "unit_budget": unit_budget(p)}
                for p in pred
            ],
            "total_budget": result.total_budget_npr,
            "unmatched_expected": [
                gold[i]["name"] for i in range(len(gold)) if i not in {g for g, _ in matches}
            ],
            "unexpected_predicted": [
                pred[i].name for i in range(len(pred)) if i not in {p for _, p in matches}
            ],
        }
        return output, scores
