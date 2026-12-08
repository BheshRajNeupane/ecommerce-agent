"""Run simple tool calling in-process (no server, no curl) and print every step.

    .venv/bin/python scripts/tool_calling_demo.py                       # 4 sample questions
    .venv/bin/python scripts/tool_calling_demo.py "school bag under 2500"

Uses the AI-only .env (Groq or Claude key, QDRANT_URL=:memory:, SEED_DEMO_DATA=true,
NEST_ENABLED=false). Real LLM calls: costs a little on Claude, free on Groq.
"""

import asyncio
import sys

from ai_service.agents.simple_tool_agent import run_tool_agent
from ai_service.core.context import RequestContext
from ai_service.core.logging import configure_logging
from ai_service.runtime import Runtime
from ai_service.settings import get_settings
from ai_service.tools.registry import available_tools

QUESTIONS = [
    "waterproof trekking shoes under 5000",  # → search_products with max_price_npr
    "what is your return policy for electronics?",  # → faq_lookup
    "I need a steel water bottle. Can I pay with eSewa?",  # → both tools, often in ONE turn
    "hello, who are you?",  # → no tool, direct answer
]


async def main(questions: list[str]) -> None:
    settings = get_settings()
    configure_logging(settings)
    rt = await Runtime.start(settings)  # Qdrant (+ demo data), embedder, optional Nest
    try:
        tools = available_tools("customer", nest_enabled=rt.nest is not None)
        print("tools offered:", [t.name for t in tools])
        ctx = RequestContext(
            user_id="demo_user",
            role="customer",
            vendor_id=None,
            trace_id="demo",
            exp=9_999_999_999,
            raw_ctx="",
            raw_sig="",
        )
        for q in questions:
            r = await run_tool_agent(q, ctx, tools)
            print("\n" + "=" * 70)
            print("Q:", q)
            for s in r.steps:
                print(f"  step {s.step} → {s.tool}({s.args})  {'ok' if s.ok else 'ERROR'}")
                print(f"           {s.output_preview[:150]}")
            print("A:", r.answer)
            print("product_ids:", r.product_ids, "| stopped:", r.stopped_reason)
            print("usage:", r.usage)
    finally:
        await rt.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or QUESTIONS))
