"""Unit tests for OpenTelemetry instrumentation in observability and agent telemetry."""

from __future__ import annotations

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from oswald.core.agents.telemetry import agent_scope, complete, tool_call
from oswald.core.llm.adapters.fake import FakeLLMClient
from oswald.core.llm.types import LLMRequest, LLMResponse, Message, Role, StopReason, TokenUsage
from oswald.observability import configure_otel


async def test_otel_records_agent_llm_and_tool_spans_and_metrics() -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    configure_otel(
        service_name="oswald-test",
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )

    fake_llm = FakeLLMClient()
    fake_llm.enqueue(
        LLMResponse(
            content="done",
            stop_reason=StopReason.END_TURN,
            usage=TokenUsage(prompt_tokens=15, completion_tokens=25, total_tokens=40),
            model="test-model",
        )
    )

    async with agent_scope("planner", "task-otel", 1):
        await complete(
            fake_llm,
            LLMRequest(
                model="test-model",
                messages=[Message(role=Role.USER, content="hello")],
            ),
            turn=1,
        )
        with tool_call("list_files"):
            pass

    spans = exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    assert "oswald.llm.complete" in span_names
    assert "oswald.tool.list_files" in span_names
    assert "oswald.agent.planner" in span_names

    agent_span = next(s for s in spans if s.name == "oswald.agent.planner")
    assert agent_span.attributes is not None
    assert agent_span.attributes["oswald.task_id"] == "task-otel"
    assert agent_span.attributes["oswald.agent.tokens_in"] == 15
    assert agent_span.attributes["oswald.agent.tokens_out"] == 25

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names = {
        m.name
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    }
    assert "oswald.llm.duration_seconds" in metric_names
    assert "oswald.llm.tokens" in metric_names
    assert "oswald.tool.calls" in metric_names
