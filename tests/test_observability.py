"""Tracing tests: a REAL Langfuse client exporting to an in-memory OTel exporter (no server)."""

import json
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ai_service.core.errors import UnprocessableError
from ai_service.observability.masking import mask_trace_data
from ai_service.observability.schema import TraceMetadata
from ai_service.observability.tracing import LangfuseTracer

LEVEL = "langfuse.observation.level"
INPUT = "langfuse.observation.input"


@pytest.fixture
def traced():
    exporter = InMemorySpanExporter()
    key = f"pk-lf-{uuid.uuid4().hex}"  # Langfuse keeps one client per public key: isolate tests
    client = Langfuse(
        public_key=key,
        secret_key="sk-lf-test",  # noqa: S106 - fake key, exporter is in-memory
        base_url="http://127.0.0.1:9",
        tracer_provider=TracerProvider(),  # isolated from any global provider
        span_exporter=exporter,
        mask=mask_trace_data,
    )
    tracer = LangfuseTracer(SimpleNamespace(langfuse_public_key=key), client=client)

    def spans():
        client.flush()
        return {s.name: s for s in exporter.get_finished_spans()}

    yield tracer, spans
    client.shutdown()


META = TraceMetadata(feature="search", endpoint="POST /v1/search", user_id="u1", role="customer")


async def test_request_step_and_langchain_nest_under_one_trace(traced):
    tracer, spans = traced
    with tracer.trace_request("search.smart", META, input={"q": "shoes"}) as t:
        with tracer.trace_step("understand_query"):
            pass
        await RunnableLambda(lambda x: x).ainvoke(1, config=tracer.langchain_config(run_name="lc"))
    s = spans()
    root = s["search.smart"]
    assert t.trace_id and len(t.trace_id) == 32
    assert root.attributes["user.id"] == "u1"
    for child in ("understand_query", "lc"):
        assert s[child].context.trace_id == root.context.trace_id
        assert s[child].parent.span_id == root.context.span_id
    assert json.loads(root.attributes["langfuse.observation.metadata.success"]) is True


@pytest.mark.parametrize(
    ("exc", "level"), [(UnprocessableError("bad pdf"), "WARNING"), (RuntimeError("boom"), "ERROR")]
)
async def test_errors_are_recorded_and_reraised(traced, exc, level):
    tracer, spans = traced
    with pytest.raises(type(exc)), tracer.trace_request("search.smart", META):
        raise exc
    root = spans()["search.smart"]
    assert root.attributes[LEVEL] == level
    assert type(exc).__name__ in root.attributes["langfuse.observation.status_message"]


async def test_pii_and_secrets_are_masked_before_export(traced):
    tracer, spans = traced
    with tracer.trace_request(
        "search.smart", META, input={"q": "mail a@b.com", "api_key": "sk-123"}
    ):
        pass
    exported = spans()["search.smart"].attributes[INPUT]
    assert "a@b.com" not in exported and "sk-123" not in exported
    assert "[email]" in exported and "[secret]" in exported


async def test_tracing_failure_never_breaks_the_request(traced, monkeypatch):
    tracer, _ = traced

    def broken(**_):
        raise RuntimeError("langfuse down")

    monkeypatch.setattr(tracer.client, "start_as_current_observation", broken)
    with tracer.trace_request("search.smart", META) as t, tracer.trace_step("x") as step:
        step.set_output("ok")  # no-op handle, no exception
    assert t.trace_id is None


async def test_disabled_tracer_is_a_noop():
    off = LangfuseTracer(
        SimpleNamespace(langfuse_enabled=False, langfuse_public_key="pk", langfuse_secret_key="sk")  # noqa: S106
    )
    with off.trace_request("x", META) as t:
        t.set_output({"a": 1})
    assert off.enabled is False and t.trace_id is None
    assert "callbacks" not in off.langchain_config()
    assert off.score("user_feedback", 1.0, trace_id="0" * 32) is False


def test_mask_keeps_token_counts_and_truncates():
    out = mask_trace_data(
        data={"input_tokens": 12, "authorization": "Bearer x", "text": "x" * 5000}
    )
    assert out["input_tokens"] == 12
    assert out["authorization"] == "[secret]"
    assert "truncated" in out["text"]


def test_metadata_schema_is_flat_strings_within_limits():
    meta = TraceMetadata(feature="search", request_id="r" * 500, tenant_id=None)
    out = meta.as_metadata()
    assert out["feature"] == "search" and "tenant_id" not in out
    assert all(isinstance(v, str) and len(v) <= 200 for v in out.values())
