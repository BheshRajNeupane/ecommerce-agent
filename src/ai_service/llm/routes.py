"""Feature → model table. To change a model, effort or limit, edit ONE line here.

Why per-feature routes:
- chat needs a strong model; classification/rewrite needs a fast cheap one
- each route gets its own limits, so a runaway prompt in one feature can't burn the budget of another
- cost is reported per route (ai.llm_call.route)
"""

from dataclasses import dataclass
from typing import Literal

Effort = Literal["low", "medium", "high"]
Thinking = Literal["adaptive", "disabled"]

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"


@dataclass(frozen=True, slots=True)
class Route:
    model: str
    max_tokens: int
    effort: Effort | None = None
    # None = model default. Opus 5.5 can't disable thinking; Haiku 5.5 can (at effort high or below).
    thinking: Thinking | None = None
    timeout_s: float = 60.0
    max_retries: int = 2
    # Opus 5.5 / Sonnet 5.5 reject forced tool_choice → structured output must use json_schema.
    forced_tool_choice_ok: bool = True


ROUTES: dict[str, Route] = {
    # Reasoning routes (Opus): adaptive thinking, effort tuned per route
    "customer_chat": Route(OPUS, 4096, effort="low", forced_tool_choice_ok=False),
    "vendor_copilot": Route(OPUS, 8192, effort="medium", forced_tool_choice_ok=False),
    "rag_answer": Route(OPUS, 2048, effort="low", forced_tool_choice_ok=False),
    # Fast classification / rewrite routes (Haiku): thinking off, short timeouts, 1 retry
    "intent_router": Route(HAIKU, 256, effort="low", thinking="disabled", timeout_s=8, max_retries=1),
    "query_understanding": Route(HAIKU, 512, effort="low", thinking="disabled", timeout_s=8, max_retries=1),
    "query_rewrite": Route(HAIKU, 256, effort="low", thinking="disabled", timeout_s=8, max_retries=1),
    "source_selector": Route(HAIKU, 256, effort="low", thinking="disabled", timeout_s=8, max_retries=1),
    # Document extraction: Haiku first, Opus as fallback when Haiku's output fails validation
    "shopping_list_extract": Route(HAIKU, 2048, effort="low", thinking="disabled", timeout_s=20, max_retries=1),
    "shopping_list_extract_strong": Route(OPUS, 4096, effort="low", timeout_s=40, forced_tool_choice_ok=False),
    # Background routes (Haiku)
    "review_summary": Route(HAIKU, 1024, effort="low", thinking="disabled"),
    "memory_extract": Route(HAIKU, 1024, effort="low", thinking="disabled"),
}


# LLM_PROVIDER=groq: Claude model in the table above → Groq model (free tier).
# Strong/reasoning routes → 120b, fast classification/extraction routes → 20b.
GROQ_MODELS: dict[str, str] = {
    OPUS: "openai/gpt-oss-120b",
    HAIKU: "openai/gpt-oss-20b",
}


def groq_model_for(claude_model: str) -> str:
    return GROQ_MODELS.get(claude_model, "openai/gpt-oss-120b")


def get_route(name: str) -> Route:
    try:
        return ROUTES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown LLM route '{name}'. Add it to llm/routes.py") from exc
