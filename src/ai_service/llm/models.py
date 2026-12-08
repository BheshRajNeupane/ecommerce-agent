"""Builds LangChain chat models. The ONLY place chat models are constructed.

Everything else calls get_chat_model("route") / get_structured_model("route", Schema).

Provider is chosen by LLM_PROVIDER in .env:
- "anthropic" → ChatAnthropic (Claude), model from llm/routes.py
- "groq"      → ChatGroq (free tier), model mapped in llm/routes.py GROQ_MODELS
"""

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from ai_service.core.errors import LLMNotConfiguredError
from ai_service.core.flow import flow
from ai_service.llm.callbacks import FlowLLMHandler
from ai_service.llm.routes import get_route, groq_model_for
from ai_service.settings import get_settings


def _require_key(name: str, secret: Any, route_name: str) -> str:
    value = secret.get_secret_value().strip() if secret else ""
    if not value:
        raise LLMNotConfiguredError(f"{name} is empty in ai-systems/.env (needed by LLM route '{route_name}').")
    return value


def _build_anthropic(route_name: str) -> BaseChatModel:
    """Notes for current Claude models:
    - do NOT pass temperature/top_p: Opus 5.5 / Sonnet 5.5 / Haiku 5.5 reject them
    - effort goes through model_kwargs (output_config).
    """
    from langchain_anthropic import ChatAnthropic

    route = get_route(route_name)
    settings = get_settings()
    kwargs: dict[str, Any] = {
        "model": route.model,
        "max_tokens": route.max_tokens,
        "timeout": route.timeout_s,
        "max_retries": route.max_retries,
        "api_key": _require_key("ANTHROPIC_API_KEY", settings.anthropic_api_key, route_name),
        "callbacks": [FlowLLMHandler(route_name)],  # console data-flow trace of every call
    }
    if route.thinking == "disabled":
        kwargs["thinking"] = {"type": "disabled"}
    if route.effort and settings.llm_send_effort:
        kwargs["model_kwargs"] = {"output_config": {"effort": route.effort}}
    flow(
        f"build ChatAnthropic for route '{route_name}'",
        inp={"route": route_name},
        out={"model": route.model, "max_tokens": route.max_tokens, "effort": route.effort, "thinking": route.thinking},
        next_="cached (lru_cache) → reused by chains/*",
    )
    return ChatAnthropic(**kwargs)


def _build_groq(route_name: str) -> BaseChatModel:
    """gpt-oss models are reasoning models: reasoning tokens count toward max_tokens,
    so the budget is raised (min 2048) and reasoning_effort follows the route's effort."""
    from langchain_groq import ChatGroq

    route = get_route(route_name)
    settings = get_settings()
    model = groq_model_for(route.model)
    max_tokens = max(route.max_tokens, 2048)
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "timeout": route.timeout_s,
        "max_retries": route.max_retries,
        "api_key": _require_key("GROQ_API_KEY", settings.groq_api_key, route_name),
        "callbacks": [FlowLLMHandler(route_name)],
    }
    if route.effort and model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = route.effort
    flow(
        f"build ChatGroq for route '{route_name}'",
        inp={"route": route_name, "claude_model_in_routes": route.model},
        out={"model": model, "max_tokens": max_tokens, "reasoning_effort": kwargs.get("reasoning_effort")},
        next_="cached (lru_cache) → reused by chains/*",
    )
    return ChatGroq(**kwargs)


@lru_cache(maxsize=32)
def get_chat_model(route_name: str) -> BaseChatModel:
    """One cached chat model per route (connection pool is reused)."""
    provider = get_settings().llm_provider.lower()
    if provider == "groq":
        return _build_groq(route_name)
    if provider == "anthropic":
        return _build_anthropic(route_name)
    raise LLMNotConfiguredError(f"Unknown LLM_PROVIDER '{provider}'. Use 'anthropic' or 'groq'.")


def get_structured_model(route_name: str, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """Model that returns an instance of `schema`.

    - Anthropic Haiku routes (thinking disabled): forced tool call.
    - Anthropic Opus/Sonnet 5.5 routes: forced tool_choice returns 400 → native JSON-schema output.
    - Groq: tool calling (function_calling) works on gpt-oss models.
    """
    route = get_route(route_name)
    model = get_chat_model(route_name)
    if get_settings().llm_provider.lower() == "groq":
        method = "function_calling"
    else:
        method = "function_calling" if route.forced_tool_choice_ok else "json_schema"
    flow(
        f"structured output for route '{route_name}'",
        inp={"schema": schema.__name__},
        out={"method": method},
        next_=f"LLM reply is parsed into {schema.__name__} (pydantic)",
    )
    return model.with_structured_output(schema, method=method)
