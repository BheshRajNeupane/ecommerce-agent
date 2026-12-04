from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from ai_service.llm.callbacks import CostLedgerHandler


async def test_cost_ledger_records_usage():
    rows: list[dict] = []

    async def sink(row: dict) -> None:
        rows.append(row)

    handler = CostLedgerHandler(route="customer_chat", sink=sink, user_id="u_1", thread_id="t_1")
    run_id = uuid4()
    await handler.on_chat_model_start({}, [[]], run_id=run_id)

    message = AIMessage(
        content="hi",
        usage_metadata={
            "input_tokens": 1000,  # includes the 800 cache-read tokens
            "output_tokens": 50,
            "total_tokens": 1050,
            "input_token_details": {"cache_read": 800},
        },
        response_metadata={"model": "claude-opus-5-5", "stop_reason": "end_turn"},
    )
    await handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)

    assert len(rows) == 1
    row = rows[0]
    assert row["route"] == "customer_chat" and row["user_id"] == "u_1"
    assert row["cache_read_tokens"] == 800
    # 200 uncached × $4 + 800 cached × $0.20 + 50 out × $20, per 1M
    assert row["cost_usd"] == round((200 * 4 + 800 * 0.2 + 50 * 20) / 1_000_000, 6)
    assert handler.totals["calls"] == 1


async def test_failing_sink_does_not_raise():
    async def broken(row: dict) -> None:
        raise RuntimeError("db down")

    handler = CostLedgerHandler(route="x", sink=broken)
    msg = AIMessage(content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
    await handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=uuid4())
