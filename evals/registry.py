"""Suite registry.

Suites live in group folders, each with its own datasets/:

    evals/custom/   our own suites: search routing/understanding, shopping list, RAG answers

Add a suite: write evals/<group>/<name>.py + evals/<group>/datasets/<name>.jsonl, register it here.
"""

from evals.core import Suite
from evals.custom.query_routing import QueryRoutingSuite
from evals.custom.query_understanding import QueryUnderstandingSuite
from evals.custom.rag_answer import RagAnswerSuite
from evals.custom.shopping_list import ShoppingListSuite


def all_suites(*, use_judge: bool = True) -> dict[str, Suite]:
    suites: list[Suite] = [
        QueryRoutingSuite(),
        QueryUnderstandingSuite(),
        ShoppingListSuite(),
        RagAnswerSuite(use_judge=use_judge),
    ]
    return {s.name: s for s in suites}
