"""Langfuse tracing (optional, production-safe).

Data model (Langfuse v4, OpenTelemetry based):

    trace  (one per API request; carries user_id, session_id, tags, version, environment)
      └ span "search.smart"                      ← tracer.trace_request(...)   root, HTTP status
          ├ span "understand_query"              ← tracer.trace_step(...)      plain Python code
          │   └ generation "ChatAnthropic"       ← CallbackHandler (auto)      model, tokens, cost
          └ chain "hybrid_search"                ← CallbackHandler (auto)
              ├ retriever "ProductRetriever"
              │   └ embedding "embed_query"      ← tracer.trace_step(as_type="embedding")
              └ span "rerank"
      + scores (user_feedback, search_zero_results, LLM-as-judge ...) attached to the trace

    Every LLM call is its own generation. Cost is computed per generation by Langfuse from the
    model price table (scripts/langfuse_sync_models.py), and parents only sum children, so
    nothing is double-counted.

Safety rules (enforced here, so call sites stay simple):
    - Off (no keys / LANGFUSE_ENABLED=false / package missing) → every method is a no-op.
    - Any Langfuse error is logged and swallowed; the request continues. Errors raised by
      YOUR code inside a trace are recorded and re-raised unchanged.
    - Spans are exported by a background thread in batches: no network I/O on the request path.
    - All input/output/metadata pass through masking.mask_trace_data (PII + secrets).

Usage:
    tracer = get_tracer()
    meta = TraceMetadata(feature="search", endpoint="POST /v1/search", user_id=ctx.user_id)
    with tracer.trace_request("search.smart", meta, input={...}) as t:
        result = await chain.ainvoke(x, config=tracer.langchain_config())
        t.set_output({...})
    response.headers["X-Trace-Id"] = t.trace_id

Setup (self-hosted, see docker-compose.langfuse.yml):
    pip install -e ".[observability]"
    make langfuse-env && make langfuse-up     # UI http://localhost:3001
    python scripts/langfuse_sync_models.py    # once per price change: model prices → Langfuse
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.runnables import RunnableConfig

from ai_service import __version__
from ai_service.core.logging import get_logger
from ai_service.observability.masking import mask_trace_data
from ai_service.observability.schema import TraceMetadata
from ai_service.settings import Settings, get_settings

if TYPE_CHECKING:
    from langfuse import Langfuse

log = get_logger(__name__)

ObservationType = Literal[
    "span", "agent", "tool", "chain", "retriever", "evaluator", "guardrail", "embedding"
]


class TraceHandle:
    """What `with tracer.trace_request(...)` / `trace_step(...)` yields.

    Works the same whether tracing is on or off (span=None → every method is a no-op),
    so call sites never need `if span is not None`.
    """

    __slots__ = ("_span",)

    def __init__(self, span: Any | None) -> None:
        self._span = span

    @property
    def trace_id(self) -> str | None:
        return getattr(self._span, "trace_id", None)

    @property
    def observation_id(self) -> str | None:
        return getattr(self._span, "id", None)

    def set_output(self, output: Any) -> None:
        self._update(output=output)

    def set_metadata(self, **metadata: Any) -> None:
        self._update(metadata=metadata)

    def _update(self, **kwargs: Any) -> None:
        if self._span is None:
            return
        try:
            self._span.update(**kwargs)
        except Exception as exc:
            log.warning("langfuse_span_update_failed", error=str(exc))

    def record_error(self, exc: BaseException) -> None:
        """4xx (client mistakes) → WARNING, everything else → ERROR. Filterable in the UI."""
        status = int(getattr(exc, "status_code", 500))
        self._update(
            level="WARNING" if status < 500 else "ERROR",
            status_message=f"{type(exc).__name__}: {str(exc)[:500]}",
            metadata={"success": False, "http_status": status, "error_type": type(exc).__name__},
        )


_NOOP = TraceHandle(None)


class LangfuseTracer:
    """Owns the Langfuse client and every tracing helper. One per process (get_tracer)."""

    def __init__(self, settings: Settings | None = None, *, client: Langfuse | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Langfuse | None = client
        self._initialised = client is not None  # injected client (tests) skips lazy init
        self._lock = threading.Lock()

    # ---- client lifecycle -------------------------------------------------------------

    @property
    def client(self) -> Langfuse | None:
        """Lazily created Langfuse client, or None when tracing is off."""
        if not self._initialised:
            with self._lock:
                if not self._initialised:
                    self._client = self._create_client()
                    self._initialised = True
        return self._client

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def _create_client(self) -> Langfuse | None:
        s = self._settings
        if not s.langfuse_enabled or not (s.langfuse_public_key and s.langfuse_secret_key):
            return None
        try:
            from langfuse import Langfuse
        except ImportError:
            log.warning("langfuse_not_installed", hint='pip install -e ".[observability]"')
            return None
        try:
            client = Langfuse(
                public_key=s.langfuse_public_key,
                secret_key=s.langfuse_secret_key.get_secret_value(),
                base_url=s.langfuse_host or None,  # None → Langfuse Cloud
                environment=s.env,  # local / staging / production
                release=__version__,  # compare behaviour across deploys
                sample_rate=s.langfuse_sample_rate,  # 1.0 = all traces; lower under heavy load
                timeout=s.langfuse_timeout_s,  # export HTTP timeout (background thread)
                flush_interval=s.langfuse_flush_interval_s,
                mask=mask_trace_data,  # PII + secrets never leave the process
            )
        except Exception as exc:  # bad config must not stop the app from booting
            log.error("langfuse_init_failed", error=str(exc))
            return None
        log.info(
            "langfuse_enabled",
            host=s.langfuse_host or "cloud",
            env=s.env,
            sample_rate=s.langfuse_sample_rate,
        )
        return client

    def check_connection(self) -> bool:
        """Blocking credentials check, for startup/readiness logs. Never raises."""
        client = self.client
        if client is None:
            return False
        try:
            return bool(client.auth_check())
        except Exception as exc:
            log.warning("langfuse_unreachable", error=str(exc))
            return False

    def shutdown(self) -> None:
        """Flush buffered spans and stop the exporter. Call in app lifespan shutdown and
        at the end of scripts (short-lived processes lose unflushed spans)."""
        if self._client is None:
            return
        try:
            self._client.shutdown()
        except Exception as exc:
            log.warning("langfuse_shutdown_failed", error=str(exc))

    # ---- LangChain integration (LLM calls, chains, retrievers, tools) -------------------

    def handler(self) -> Any | None:
        """Fresh LangChain CallbackHandler (one per request; it keeps per-run state)."""
        if not self.enabled:
            return None
        try:
            from langfuse.langchain import CallbackHandler

            return CallbackHandler(public_key=self._settings.langfuse_public_key)
        except Exception as exc:
            log.warning("langfuse_handler_failed", error=str(exc))
            return None

    def langchain_config(
        self, *, metadata: dict[str, Any] | None = None, **extra: Any
    ) -> RunnableConfig:
        """RunnableConfig for .ainvoke/.abatch. Nested runnables inherit it.

        metadata lands on the LangChain observations (e.g. prompt_name / prompt_version).
        """
        config: RunnableConfig = RunnableConfig(**extra)  # type: ignore[typeddict-item]
        if metadata:
            config["metadata"] = {**config.get("metadata", {}), **metadata}
        handler = self.handler()
        if handler is not None:
            config["callbacks"] = [*config.get("callbacks", []), handler]  # type: ignore[list-item]
        return config

    # ---- manual observations -------------------------------------------------------------

    @contextmanager
    def trace_request(
        self, name: str, meta: TraceMetadata, *, input: Any = None
    ) -> Iterator[TraceHandle]:  # noqa: A002
        """Root observation for one API request. Records success/HTTP status, or the error
        (level, type, message) and re-raises it. Duration comes from the span timestamps."""
        client = self.client
        if client is None:
            yield _NOOP
            return

        stack = ExitStack()
        try:
            from langfuse import propagate_attributes

            span = stack.enter_context(
                client.start_as_current_observation(
                    as_type="span", name=name, input=input, metadata={"endpoint": meta.endpoint}
                )
            )
            stack.enter_context(
                propagate_attributes(
                    trace_name=name,
                    user_id=meta.user_id,
                    session_id=meta.session_id,
                    version=meta.app_version,
                    tags=meta.tags(),
                    metadata=meta.as_metadata(),
                )
            )
        except Exception as exc:  # tracing broken → serve the request untraced
            stack.close()
            log.warning("langfuse_trace_start_failed", name=name, error=str(exc))
            yield _NOOP
            return

        with stack:
            handle = TraceHandle(span)
            try:
                yield handle
            except BaseException as exc:
                handle.record_error(exc)
                raise
            handle.set_metadata(success=True, http_status=200)

    @contextmanager
    def trace_step(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        input: Any = None,  # noqa: A002
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,  # e.g. model="bge-m3" for as_type="embedding"
    ) -> Iterator[TraceHandle]:
        """Child observation for non-LangChain code (cache, rules, embeddings, rerank, HTTP).
        Nests under the current observation. Errors are recorded and re-raised."""
        client = self.client
        if client is None:
            yield _NOOP
            return
        try:
            cm = client.start_as_current_observation(
                as_type=as_type, name=name, input=input, metadata=metadata, **kwargs
            )
            span = cm.__enter__()
        except Exception as exc:
            log.warning("langfuse_step_start_failed", name=name, error=str(exc))
            yield _NOOP
            return

        handle = TraceHandle(span)
        try:
            yield handle
        except BaseException as exc:
            handle.record_error(exc)
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        cm.__exit__(None, None, None)

    # ---- evaluation ----------------------------------------------------------------------

    def score(
        self,
        name: str,
        value: float,
        *,
        trace_id: str | None = None,
        observation_id: str | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Attach a numeric score (feedback, eval result) to a trace. trace_id=None → current trace.
        Sent asynchronously with the span batch. Returns False if it could not be queued."""
        client = self.client
        if client is None:
            return False
        try:
            trace_id = trace_id or client.get_current_trace_id()
            if trace_id is None:
                return False
            client.create_score(
                name=name,
                value=value,
                trace_id=trace_id,
                observation_id=observation_id,
                data_type="NUMERIC",
                comment=comment,
                metadata=metadata,
            )
            return True
        except Exception as exc:
            log.warning("langfuse_score_failed", name=name, error=str(exc))
            return False


@lru_cache(maxsize=1)
def get_tracer() -> LangfuseTracer:
    """Process-wide tracer. Tests build their own LangfuseTracer(settings, client=...)."""
    return LangfuseTracer()


def callbacks_for(ctx: Any, route: str, thread_id: str, message_id: str) -> list[Any]:
    """Ledger + audit + Langfuse."""
    raise NotImplementedError
