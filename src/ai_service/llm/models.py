"""Builds LangChain chat models. The ONLY place ChatAnthropic is constructed.

Everything else calls get_chat_model("route") / get_structured_model("route", Schema).
"""

from functools import lru_cache
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from ai_service.llm.routes import get_route
from ai_service.settings import get_settings


@lru_cache(maxsize=32)
def get_chat_model(route_name: str) -> ChatAnthropic:
    """One cached ChatAnthropic per route (connection pool is reused).

    Notes for current Claude models:
    - do NOT pass temperature/top_p: Opus 5.5 / Sonnet 5.5 / Haiku 5.5 reject them
    - effort goes through model_kwargs (output_config). If your langchain-anthropic version
      has a first-class `effort` field, prefer that and drop model_kwargs.
    """
    route = get_route(route_name)
    settings = get_settings()

    kwargs: dict[str, Any] = {
        "model": route.model,
        "max_tokens": route.max_tokens,
        "timeout": route.timeout_s,
        "max_retries": route.max_retries,
    }
    if settings.anthropic_api_key:
        kwargs["api_key"] = settings.anthropic_api_key.get_secret_value()
    if route.thinking == "disabled":
        kwargs["thinking"] = {"type": "disabled"}
    if route.effort and settings.llm_send_effort:
        kwargs["model_kwargs"] = {"output_config": {"effort": route.effort}}

    return ChatAnthropic(**kwargs)


def get_structured_model(route_name: str, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """Model that returns an instance of `schema`.

    - Haiku routes (thinking disabled): default method = forced tool call. Fine there.
    - Opus/Sonnet 5.5 routes: forced tool_choice returns 400 → use native JSON-schema output.
      If your langchain-anthropic version doesn't support method="json_schema", upgrade it.
    """
    route = get_route(route_name)
    model = get_chat_model(route_name)
    if route.forced_tool_choice_ok:
        return model.with_structured_output(schema)
    return model.with_structured_output(schema, method="json_schema")
