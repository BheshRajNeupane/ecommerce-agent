"""Send one real trace to Langfuse (the shopping-list extract chain, no Qdrant/Nest needed).

    python scripts/langfuse_smoke.py

Needs in .env: ANTHROPIC_API_KEY, GATEWAY_HMAC_SECRET, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY,
LANGFUSE_HOST. Then open Langfuse → Tracing → trace "shopping_list.smoke".
"""

import asyncio

from ai_service.chains.shopping_list import shopping_list_chain
from ai_service.core.logging import configure_logging
from ai_service.observability.schema import TraceMetadata
from ai_service.observability.tracing import get_tracer
from ai_service.settings import get_settings

SAMPLE = """School list - Grade 5
1. School shoes (black, size 4) x1 - Rs 2500
2. Water bottle x2 - Rs 800
3. Notebooks 200 pages x10
Total budget: Rs 6000
"""


async def main() -> None:
    configure_logging(get_settings())
    tracer = get_tracer()
    if not tracer.enabled:
        raise SystemExit("Langfuse is off: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env")

    meta = TraceMetadata(feature="shopping_list", user_id="smoke-user", session_id="smoke-session")
    with tracer.trace_request("shopping_list.smoke", meta, input={"chars": len(SAMPLE)}) as trace:
        result = await shopping_list_chain().ainvoke(
            {"document": SAMPLE}, config=tracer.langchain_config(run_name="extract_shopping_list")
        )
        trace.set_output(result.model_dump())
    trace_id = trace.trace_id

    print(result.model_dump_json(indent=2))
    print(f"\ntrace id: {trace_id}")
    tracer.shutdown()  # scripts exit fast: flush or the trace is lost


if __name__ == "__main__":
    asyncio.run(main())
