"""Suite registry.

Add a suite: write evals/suites/<name>.py + evals/datasets/<name>.jsonl, register it here.
"""

from evals.core import Suite
from evals.suites.query_routing import QueryRoutingSuite
from evals.suites.query_understanding import QueryUnderstandingSuite
from evals.suites.rag_answer import RagAnswerSuite
from evals.suites.shopping_list import ShoppingListSuite


def all_suites(*, use_judge: bool = True) -> dict[str, Suite]:
    suites: list[Suite] = [
        QueryRoutingSuite(),
        QueryUnderstandingSuite(),
        ShoppingListSuite(),
        RagAnswerSuite(use_judge=use_judge),
    ]
    return {s.name: s for s in suites}
