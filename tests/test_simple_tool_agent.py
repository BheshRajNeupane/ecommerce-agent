"""Simple tool-calling loop with a scripted fake model: no API key, no network."""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from ai_service.agents.simple_tool_agent import STOPPED_MESSAGE, history_from_dicts, run_tool_agent
from ai_service.tools.customer.product_tools import search_products
from ai_service.tools.customer.support_tools import faq_lookup
from ai_service.tools.registry import available_tools


class ScriptedModel:
    """Plays back prepared AI replies and records what the model 'saw' each turn."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.seen: list[list[Any]] = []
        self.bound: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "ScriptedModel":
        self.bound = [t.name for t in tools]
        return self

    async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
        self.seen.append(list(messages))
        return self.replies.pop(0)


def call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


PRODUCTS = [
    {"product_id": "p103", "title": "Caliber Trekking Shoes", "vendor_name": "Demo", "rating": 4.3}
]


async def test_tool_call_then_final_answer(ctx, fake_deps):
    fake_deps(payloads=PRODUCTS, nest={"/internal-ai/search/keyword": {"items": []}})
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "search_products", {"query": "trekking shoes", "max_price_npr": 5000}, "c1"
                    )
                ],
            ),
            AIMessage(content="Caliber Trekking Shoes fit your budget."),
        ]
    )
    result = await run_tool_agent("trekking shoes under 5000", ctx, [search_products], model=model)

    assert result.stopped_reason == "final_answer"
    assert result.answer == "Caliber Trekking Shoes fit your budget."
    assert [(s.tool, s.ok) for s in result.steps] == [("search_products", True)]
    assert result.product_ids == ["p103"]
    # 2nd model turn saw: system, user, AI(tool call), ToolMessage answering c1
    second_turn = model.seen[1]
    assert isinstance(second_turn[-1], ToolMessage) and second_turn[-1].tool_call_id == "c1"
    assert "p103" in second_turn[-1].content
    assert model.bound == ["search_products"]


async def test_parallel_tool_calls_answered_in_order(ctx, fake_deps):
    fake_deps(payloads=PRODUCTS, nest={"/internal-ai/search/keyword": {"items": []}})
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call("search_products", {"query": "bottle"}, "a"),
                    call("faq_lookup", {"question": "esewa?"}, "b"),
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    result = await run_tool_agent(
        "bottle + esewa?", ctx, [search_products, faq_lookup], model=model
    )
    tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["a", "b"]  # one ToolMessage per call, same order
    assert len(result.steps) == 2


async def test_unknown_tool_becomes_error_message(ctx, fake_deps):
    fake_deps()
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("delete_database", {}, "x")]),
            AIMessage(content="Sorry, I can't do that."),
        ]
    )
    result = await run_tool_agent("drop everything", ctx, [search_products], model=model)
    assert result.steps[0].ok is False
    assert "Unknown tool" in result.steps[0].output_preview
    assert result.answer == "Sorry, I can't do that."


async def test_bad_arguments_go_back_to_model(ctx, fake_deps):
    fake_deps()
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("search_products", {"query": "x", "max_price_npr": -5}, "v")],
            ),
            AIMessage(content="ok"),
        ]
    )
    # registry tools have handle_validation_error=True → error ToolMessage, no crash
    tool = next(
        t for t in available_tools("customer", nest_enabled=False) if t.name == "search_products"
    )
    result = await run_tool_agent("x", ctx, [tool], model=model)
    assert result.steps[0].ok is False
    assert result.answer == "ok"


async def test_max_steps_stops_runaway_loop(ctx, fake_deps):
    fake_deps(payloads=PRODUCTS, nest={"/internal-ai/search/keyword": {"items": []}})
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("search_products", {"query": "shoes"}, f"c{i}")])
            for i in range(3)
        ]
    )
    result = await run_tool_agent("shoes", ctx, [search_products], model=model, max_steps=3)
    assert result.stopped_reason == "max_steps"
    assert result.answer == STOPPED_MESSAGE
    assert len(result.steps) == 3


def test_available_tools_without_nest():
    names = {t.name for t in available_tools("customer", nest_enabled=False)}
    assert names == {"search_products", "faq_lookup"}
    assert len(available_tools("customer", nest_enabled=True)) == 10


def test_history_from_dicts():
    msgs = history_from_dicts(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )
    assert [type(m).__name__ for m in msgs] == ["HumanMessage", "AIMessage"]
