"""Helpers every tool uses."""

from collections.abc import Awaitable
from typing import Any, TypeVar

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException

from ai_service.core.context import RequestContext
from ai_service.core.logging import get_logger
from ai_service.tools.nest_client import NestError, NestForbidden, NestNotFound, NestUnavailable

log = get_logger(__name__)
T = TypeVar("T")


def ctx_from_config(config: RunnableConfig | None) -> RequestContext:
    """The user identity for this tool call. Comes from the graph config set by our code,
    never from model-generated arguments."""
    ctx = ((config or {}).get("configurable") or {}).get("ctx")
    if not isinstance(ctx, RequestContext):
        raise ToolException("This action needs a signed-in user.")
    return ctx


def compact(items: list[dict[str, Any]], fields: tuple[str, ...], limit: int = 8) -> list[dict[str, Any]]:
    """Keep only the fields the model needs. Smaller tool output = cheaper, faster, fewer mistakes."""
    return [{f: item.get(f) for f in fields if item.get(f) is not None} for item in items[:limit]]


def emit_ui_event(event_type: str, data: dict[str, Any]) -> None:
    """Send a UI event (product cards, compare table, confirm card) to the SSE stream.

    Works when the tool runs inside a LangGraph graph streamed with stream_mode="custom".
    Outside a graph (unit tests, plain LangChain) it's a silent no-op.
    """
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()({"type": event_type, **data})
    except Exception:  # not in a LangGraph run
        return


async def nest_call(awaitable: Awaitable[T]) -> T:
    """Run a Nest call; turn failures into short ToolException messages the model can relay."""
    try:
        return await awaitable
    except NestNotFound as exc:
        raise ToolException("Not found. Check the id or ask the shopper.") from exc
    except NestForbidden as exc:
        raise ToolException("This item doesn't belong to the current shopper.") from exc
    except NestUnavailable as exc:
        log.warning("nest_unavailable", error=str(exc))
        raise ToolException("The store service is busy right now. Ask the shopper to try again shortly.") from exc
    except NestError as exc:
        log.warning("nest_error", status=exc.status, error=str(exc))
        raise ToolException("The request could not be completed.") from exc
