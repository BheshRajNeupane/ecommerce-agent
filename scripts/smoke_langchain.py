"""Smoke-test the LangChain layer against the REAL Claude API (costs a few cents at most).

    python scripts/smoke_langchain.py llm          # plain call + usage + cost
    python scripts/smoke_langchain.py understand   # query understanding (structured output)
    python scripts/smoke_langchain.py rewrite      # query rewrite
    python scripts/smoke_langchain.py sources      # source selector
    python scripts/smoke_langchain.py tools        # does the model pick the right tool?
    python scripts/smoke_langchain.py rag          # grounded answer from fake chunks
    python scripts/smoke_langchain.py shopping [file.pdf]  # shopping list extraction (sample text if no PDF)

Needs ANTHROPIC_API_KEY and GATEWAY_HMAC_SECRET in .env. No Qdrant/Nest needed.
"""

import asyncio
import sys

from langchain_core.messages import HumanMessage

from ai_service.core.logging import configure_logging
from ai_service.llm.callbacks import CostLedgerHandler
from ai_service.llm.messages import cached_system, extract_text
from ai_service.llm.models import get_chat_model
from ai_service.prompts.registry import load_prompt
from ai_service.rag.query.rewrite import rewrite_query
from ai_service.rag.query.source_selector import select_sources
from ai_service.rag.query.understanding import understand_query
from ai_service.rag.synthesizer import synthesize_answer
from ai_service.settings import get_settings
from ai_service.tools.registry import customer_tools


async def smoke_llm() -> None:
    ledger = CostLedgerHandler(route="intent_router")
    model = get_chat_model("intent_router")
    resp = await model.ainvoke([HumanMessage("Say hello in Nepali, one line.")], config={"callbacks": [ledger]})
    print("text:", extract_text(resp))
    print("usage:", resp.usage_metadata)
    print("totals:", ledger.totals)


async def smoke_understand() -> None:
    for q in ["nike shoes", "red party dress under 3000", "gift for my dad who likes trekking", "samsng phone below 25k"]:
        print(f"{q!r:45} →", (  await understand_query(q)).model_dump(exclude_none=True))


async def smoke_rewrite() -> None:
    for q in ["ramro jutta", "samsng mobil cover", "sasto jhola for school"]:
        print(f"{q!r:30} →", await rewrite_query(q))


async def smoke_sources() -> None:
    for q in ["where is my order", "can I pay with esewa", "is this jacket warm enough?", "best laptop for students"]:
        print(f"{q!r:40} →", await select_sources(q))


async def smoke_tools() -> None:
    # Only checks WHICH tool + args the model picks. Tools are not executed.
    model = get_chat_model("customer_chat").bind_tools(list(customer_tools()))
    system = cached_system(load_prompt("customer_system"))
    for q in ["trekking shoes under 5000", "where is my last order?", "what is your return policy?", "cancel order o_123"]:
        resp = await model.ainvoke([system, HumanMessage(q)])
        calls = [(c["name"], c["args"]) for c in resp.tool_calls]
        print(f"{q!r:35} → {calls or extract_text(resp)[:80]}")
        print("   cache:", (resp.usage_metadata or {}).get("input_token_details"))


async def smoke_rag() -> None:
    chunks = [
        {"text": "Returns are accepted within 7 days of delivery if the item is unused.", "title": "Return policy", "source": "faq:returns", "kind": "policy"},
        {"text": "Refunds go back to the original payment method within 5 working days.", "title": "Refunds", "source": "faq:refunds", "kind": "policy"},
    ]
    print(await synthesize_answer("Can I return shoes after 5 days?", chunks))
    print(await synthesize_answer("Do you deliver to Jumla?", chunks))  # expect confident=False


SAMPLE_LIST = """Class 5 school shopping list (deadline: 15 Baisakh)
1. School shoes, black, size 38 ........ Rs 300
2. School bag ............................ Rs 1500
3. Water bottle x2 ....................... 500
4. Kapi (notebooks) x 10 ................. Rs 60 each
Contact: 9812345678
Total budget: Rs 3000"""


async def smoke_shopping() -> None:
    """Extraction only (LLM). Pass a PDF path to test the loader too:
    python scripts/smoke_langchain.py shopping ~/Downloads/list.pdf"""
    from ai_service.chains.shopping_list import shopping_list_chain
    from ai_service.rag.loaders import documents_to_text, load_pdf
    from ai_service.security.redaction import redact, wrap_untrusted
    from ai_service.services.shopping_list_service import unit_budget

    s = get_settings()
    if len(sys.argv) > 2:
        with open(sys.argv[2], "rb") as f:
            docs = await load_pdf(f.read(), max_bytes=s.upload_max_bytes, max_pages=s.upload_max_pages)
        print(f"loaded {len(docs)} page(s)")
        text = documents_to_text(docs, s.upload_max_chars)
    else:
        text = SAMPLE_LIST
    result = await shopping_list_chain().ainvoke({"document": wrap_untrusted(redact(text), "user_upload")})
    for item in result.items:
        print(f"- {item.name:20} qty={item.quantity:<3} unit_cap={unit_budget(item)}  attrs={item.attributes}")
    print("total budget:", result.total_budget_npr, "| notes:", result.notes)


COMMANDS = {
    "llm": smoke_llm, "understand": smoke_understand, "rewrite": smoke_rewrite,
    "sources": smoke_sources, "tools": smoke_tools, "rag": smoke_rag, "shopping": smoke_shopping,
}

if __name__ == "__main__":
    configure_logging(get_settings())
    name = sys.argv[1] if len(sys.argv) > 1 else "llm"
    if name not in COMMANDS:
        sys.exit(f"usage: python scripts/smoke_langchain.py [{'|'.join(COMMANDS)}]")
    asyncio.run(COMMANDS[name]())
