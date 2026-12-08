"""LangChain callbacks: cost ledger + tool audit.

Callbacks don't write to the DB themselves. They call an async `sink(row)` you pass in,
so they stay testable and the storage can change (Postgres repo, queue, log) without
touching this file. A failing sink is logged and never breaks the user's chat.
"""

import hashlib
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

from ai_service.core.logging import get_logger
from ai_service.llm.pricing import estimate_cost

log = get_logger(__name__)

UsageSink = Callable[[dict[str, Any]], Awaitable[None]]


async def log_sink(row: dict[str, Any]) -> None:
    """Default sink: structured log line. Replace with UsageRepository writes."""
    log.info("usage_row", **row)


class _Base(AsyncCallbackHandler):
    def __init__(
        self,
        *,
        sink: UsageSink = log_sink,
        user_id: str | None = None,
        vendor_id: str | None = None,
        thread_id: str | None = None,
        message_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.sink = sink
        self.meta = {
            "user_id": user_id,
            "vendor_id": vendor_id,
            "thread_id": thread_id,
            "message_id": message_id,
            "trace_id": trace_id,
        }
        self._starts: dict[UUID, float] = {}

    async def _emit(self, row: dict[str, Any]) -> None:
        try:
            await self.sink({**self.meta, **row})
        except Exception as exc:  # never break the chat because accounting failed
            log.warning("usage_sink_failed", error=str(exc))

    def _elapsed_ms(self, run_id: UUID) -> int | None:
        start = self._starts.pop(run_id, None)
        return int((time.monotonic() - start) * 1000) if start else None


class CostLedgerHandler(_Base):
    """One ledger row per model call + running totals for the current turn."""

    def __init__(self, route: str, prompt_version: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.route = route
        self.prompt_version = prompt_version
        self.totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "cost_usd": 0.0,
            "calls": 0,
        }

    async def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._starts[run_id] = time.monotonic()

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        latency_ms = self._elapsed_ms(run_id)
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                if message is None:
                    continue
                usage = getattr(message, "usage_metadata", None) or {}
                metadata = getattr(message, "response_metadata", None) or {}
                model = str(metadata.get("model") or metadata.get("model_name") or "unknown")

                details = usage.get("input_token_details") or {}
                cache_read = int(details.get("cache_read") or 0)
                cache_write = int(details.get("cache_creation") or 0)
                # langchain-anthropic reports input_tokens INCLUDING cache read/write tokens
                total_input = int(usage.get("input_tokens") or 0)
                uncached = max(total_input - cache_read - cache_write, 0)
                output = int(usage.get("output_tokens") or 0)

                cost = estimate_cost(
                    model,
                    uncached_input_tokens=uncached,
                    output_tokens=output,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                )
                self.totals["input_tokens"] += total_input
                self.totals["output_tokens"] += output
                self.totals["cache_read_tokens"] += cache_read
                self.totals["cache_write_tokens"] += cache_write
                self.totals["cost_usd"] = round(self.totals["cost_usd"] + cost, 6)
                self.totals["calls"] += 1

                await self._emit(
                    {
                        "kind": "llm_call",
                        "route": self.route,
                        "model": model,
                        "prompt_version": self.prompt_version,
                        "input_tokens": total_input,
                        "output_tokens": output,
                        "cache_read_tokens": cache_read,
                        "cache_write_tokens": cache_write,
                        "cost_usd": cost,
                        "latency_ms": latency_ms,
                        "stop_reason": metadata.get("stop_reason"),
                        "status": "ok",
                    }
                )

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        await self._emit(
            {
                "kind": "llm_call",
                "route": self.route,
                "prompt_version": self.prompt_version,
                "latency_ms": self._elapsed_ms(run_id),
                "status": "error",
                "error": type(error).__name__,
            }
        )


class FlowLLMHandler(AsyncCallbackHandler):
    """Prints every Claude call to the console (core/flow.py): route, model, input messages,
    output, tokens and estimated cost. Attached to every model in llm/models.py."""

    def __init__(self, route: str) -> None:
        self.route = route
        self._starts: dict[UUID, float] = {}

    async def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        from ai_service.core.flow import flow

        self._starts[run_id] = time.monotonic()
        batch = messages[0] if messages else []
        last = batch[-1] if batch else None
        flow(
            f"LLM CALL START route={self.route}",
            inp={"messages": len(batch), "last_message": getattr(last, "content", None)},
            next_="LLM provider API (Groq / Anthropic) → waiting for response",
        )

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        from ai_service.core.flow import flow
        from ai_service.llm.messages import extract_text

        start = self._starts.pop(run_id, None)
        ms = int((time.monotonic() - start) * 1000) if start else None
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                if message is None:
                    continue
                usage = getattr(message, "usage_metadata", None) or {}
                meta = getattr(message, "response_metadata", None) or {}
                tool_calls = getattr(message, "tool_calls", None) or []
                model = str(meta.get("model") or meta.get("model_name") or "unknown")
                cost = estimate_cost(
                    model,
                    uncached_input_tokens=int(usage.get("input_tokens") or 0),
                    output_tokens=int(usage.get("output_tokens") or 0),
                )
                flow(
                    f"LLM CALL END route={self.route} model={model} {ms}ms",
                    out={
                        "text": extract_text(message) or None,
                        "tool_calls": [{"name": t.get("name"), "args": t.get("args")} for t in tool_calls] or None,
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                        "est_cost_usd": round(cost, 6),
                        "stop_reason": meta.get("stop_reason"),
                    },
                    next_="output parser / structured output → back to the chain",
                )

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        from ai_service.core.flow import flow

        self._starts.pop(run_id, None)
        text = str(error)
        note = None
        if "tool_use_failed" in text or "did not call a tool" in text:
            # Groq forces a tool call for structured output. If the input is not what the
            # prompt expects (e.g. "string", a question about the bot), the model answers in
            # plain text instead → Groq rejects it with 400. The chain's fallback handles it.
            note = ("model replied with plain text instead of the required JSON tool call "
                    "(input did not look like a valid request) — not a crash, fallback takes over")
            error = f"{type(error).__name__}: 400 tool_use_failed (model did not call the tool)"
        flow(f"LLM CALL ERROR route={self.route}", error=error, note=note,
             next_="retry / fallback chain (if any)")


class ToolAuditHandler(_Base):
    """One audit row per tool call: name, hashed args, status, latency."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tools: dict[UUID, tuple[str, str]] = {}

    async def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._starts[run_id] = time.monotonic()
        name = str((serialized or {}).get("name") or "unknown")
        args_hash = hashlib.sha256(input_str.encode()).hexdigest()[:16]
        self._tools[run_id] = (name, args_hash)

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name, args_hash = self._tools.pop(run_id, ("unknown", ""))
        await self._emit(
            {
                "kind": "tool_call",
                "tool_name": name,
                "args_hash": args_hash,
                "status": "ok",
                "latency_ms": self._elapsed_ms(run_id),
            }
        )

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name, args_hash = self._tools.pop(run_id, ("unknown", ""))
        await self._emit(
            {
                "kind": "tool_call",
                "tool_name": name,
                "args_hash": args_hash,
                "status": "error",
                "error": type(error).__name__,
                "latency_ms": self._elapsed_ms(run_id),
            }
        )
