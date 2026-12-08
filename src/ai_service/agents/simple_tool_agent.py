"""Simple tool calling: the agent loop written out by hand (plain LangChain, no LangGraph).

    messages = [system, (history), user]
    repeat (max_steps):
        ai = model.bind_tools(tools).ainvoke(messages)       ① model decides
        no ai.tool_calls?  → ai.text is the final answer      ② done
        run every tool call (in parallel)                    ③ our code executes
        append ai + one ToolMessage per call                 ④ results go back
    → loop again so the model can read the results

Why write it by hand first: this is exactly what LangGraph's ToolNode + tools_condition (and
LangChain's create_agent) do for you. Seeing it once makes the LangGraph version obvious.

Safety rules kept from the design:
- the user identity (ctx) goes in config, never in tool arguments the model controls
- only tools that can run in this environment are offered (no Nest → no Nest tools)
- a broken or unknown tool becomes an error ToolMessage; the loop never crashes
- max_steps stops runaway loops (cost + latency guard)
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from ai_service.core.context import RequestContext
from ai_service.core.flow import flow
from ai_service.core.logging import get_logger
from ai_service.llm.callbacks import CostLedgerHandler
from ai_service.llm.messages import cached_system, extract_text
from ai_service.prompts.registry import load_prompt, prompt_version
from ai_service.settings import get_settings

log = get_logger(__name__)

ROUTE = "customer_chat"
SYSTEM_PROMPT = "customer_system"
MAX_STEPS = 5
STOPPED_MESSAGE = "I couldn't finish that in time. Please try a simpler question."


@dataclass
class ToolStep:
    step: int  # which model turn asked for this call
    tool: str
    args: dict[str, Any]
    ok: bool
    output_preview: str


@dataclass
class AgentResult:
    answer: str
    stopped_reason: str  # "final_answer" | "max_steps"
    steps: list[ToolStep] = field(default_factory=list)
    product_ids: list[str] = field(default_factory=list)  # for product cards in the UI
    usage: dict[str, Any] = field(default_factory=dict)  # tokens + estimated cost of this run


def _system_message() -> SystemMessage:
    text = load_prompt(SYSTEM_PROMPT)
    # cache_control blocks are Anthropic-only; other providers get a plain system message
    if get_settings().llm_provider.lower() == "anthropic":
        return cached_system(text)
    return SystemMessage(content=text)


def _product_ids(tool_name: str, message: ToolMessage) -> list[str]:
    if tool_name != "search_products" or message.status == "error":
        return []
    try:
        return [
            str(i["product_id"]) for i in json.loads(str(message.content)) if i.get("product_id")
        ]
    except (ValueError, TypeError, AttributeError):
        return []


async def _run_tool_call(
    call: dict[str, Any], tools_by_name: dict[str, BaseTool], config: RunnableConfig
) -> ToolMessage:
    """Run ONE tool call and always return a ToolMessage (success or error)."""
    tool = tools_by_name.get(call["name"])
    if tool is None:
        # The model asked for a tool it wasn't given. Tell it, so it can recover.
        return ToolMessage(
            content=f"Unknown tool '{call['name']}'. Use one of: {', '.join(tools_by_name)}.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
    try:
        # Passing the whole ToolCall dict (not just args) makes LangChain return a ToolMessage
        # with the matching tool_call_id. ToolException / bad args come back as error content
        # because the registry sets handle_tool_error / handle_validation_error.
        return await tool.ainvoke(call, config=config)
    except Exception as exc:  # a real bug in a tool: report it to the model, don't crash the run
        log.exception("tool_crashed", tool=call["name"])
        return ToolMessage(
            content=f"The tool failed ({type(exc).__name__}). Tell the shopper to try again later.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )


async def run_tool_agent(
    question: str,
    ctx: RequestContext,
    tools: list[BaseTool] | tuple[BaseTool, ...],
    *,
    history: list[BaseMessage] | None = None,
    max_steps: int = MAX_STEPS,
    model: Any | None = None,  # injectable for tests; default = the route's chat model
) -> AgentResult:
    if model is None:
        from ai_service.llm.models import get_chat_model

        model = get_chat_model(ROUTE)
    tools = list(tools)
    tools_by_name = {t.name: t for t in tools}
    llm = model.bind_tools(tools)  # sends the tools' JSON schemas with every request

    ledger = CostLedgerHandler(
        route=ROUTE, prompt_version=prompt_version(SYSTEM_PROMPT), user_id=ctx.user_id
    )
    config: RunnableConfig = {"configurable": {"ctx": ctx}, "callbacks": [ledger]}

    messages: list[BaseMessage] = [
        _system_message(),
        *(history or []),
        HumanMessage(content=question),
    ]
    result = AgentResult(answer="", stopped_reason="max_steps")
    flow(
        "simple tool agent start",
        inp={"question": question, "tools": list(tools_by_name)},
        next_="LLM decides: answer directly or call tools",
    )

    for step in range(1, max_steps + 1):
        ai: AIMessage = await llm.ainvoke(messages, config=config)  # ① model decides
        messages.append(ai)

        if not ai.tool_calls:  # ② final answer
            result.answer = extract_text(ai).strip()
            result.stopped_reason = "final_answer"
            flow(f"step {step}: final answer", out=result.answer, next_="return to caller")
            break

        flow(
            f"step {step}: model asked for {len(ai.tool_calls)} tool call(s)",
            out=[{"tool": c["name"], "args": c["args"]} for c in ai.tool_calls],
            next_="run tools in parallel → ToolMessages",
        )
        tool_messages = await asyncio.gather(  # ③ run tools
            *(_run_tool_call(c, tools_by_name, config) for c in ai.tool_calls)
        )
        # ④ All results go back together, right after the AIMessage that asked for them
        # (Claude requires every tool_use to be answered by the next message).
        messages.extend(tool_messages)

        for call, msg in zip(ai.tool_calls, tool_messages, strict=True):
            ok = msg.status != "error"
            result.steps.append(
                ToolStep(
                    step=step,
                    tool=call["name"],
                    args=call["args"],
                    ok=ok,
                    output_preview=str(msg.content)[:300],
                )
            )
            result.product_ids.extend(_product_ids(call["name"], msg))
    else:
        result.answer = STOPPED_MESSAGE
        log.warning("tool_agent_max_steps", max_steps=max_steps)

    result.product_ids = list(dict.fromkeys(result.product_ids))  # dedupe, keep order
    result.usage = dict(ledger.totals)
    flow(
        "simple tool agent done",
        out={
            "stopped": result.stopped_reason,
            "tool_calls": len(result.steps),
            "usage": result.usage,
        },
        next_="JSON → caller",
    )
    return result


def history_from_dicts(items: list[dict[str, str]]) -> list[BaseMessage]:
    """[{role: user|assistant, content}] → messages. Text only (no tool calls) on purpose:
    old tool results are not replayed, which keeps the prompt small."""
    out: list[BaseMessage] = []
    for item in items:
        if item["role"] == "user":
            out.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            out.append(AIMessage(content=item["content"]))
    return out
