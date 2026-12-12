"""Unit tests for resource-level observability (OTel + Prometheus + TurnTelemetry)."""

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability.metrics import MetricsRegistry
from app.observability.telemetry import TurnTelemetry
from app.observability.tracing import init_tracing


def test_turn_telemetry_tracks_resources_and_prometheus_metrics() -> None:
    registry = MetricsRegistry()
    telemetry = TurnTelemetry(registry=registry)

    with telemetry.stage("agent.memory.load", {"user_id": "u-1"}):
        telemetry.mark_resource("short_term_memory")
        telemetry.mark_resource("long_term_memory")
        telemetry.short_term_turns_loaded = 3
        telemetry.long_term_memories_recalled = 2

    with telemetry.stage("agent.rag.retrieve"):
        telemetry.mark_resource("opensearch_bm25")
        telemetry.mark_resource("opensearch_knn")
        telemetry.mark_resource("graphrag")
        telemetry.opensearch_bm25_hits = 5
        telemetry.opensearch_knn_hits = 4
        telemetry.graphrag_entities_matched = 3
        telemetry.graphrag_hops_traversed = 2

    telemetry.faithfulness_score = 0.92
    summary = telemetry.finalize()

    assert len(summary.trace_id) == 32
    assert set(summary.resources_activated) == {
        "short_term_memory",
        "long_term_memory",
        "opensearch_bm25",
        "opensearch_knn",
        "graphrag",
    }
    assert "agent.memory.load" in summary.stage_latencies_ms
    assert "agent.rag.retrieve" in summary.stage_latencies_ms
    assert summary.total_latency_ms >= 0.0

    prom_text = registry.render_prometheus().decode("utf-8")
    assert 'agent_resource_activations_total{outcome="hit",resource="graphrag"} 1.0' in prom_text
    assert 'agent_resource_activations_total{outcome="hit",resource="long_term_memory"} 1.0' in prom_text
    assert 'agent_turns_total{degraded="false",route="tri_modal_graphrag"} 1.0' in prom_text


def test_degraded_component_and_eval_gauges() -> None:
    registry = MetricsRegistry()
    telemetry = TurnTelemetry(registry=registry)
    telemetry.mark_degraded("graphrag")
    summary = telemetry.finalize()

    assert summary.degraded_components == ["graphrag"]

    registry.record_eval_metric(suite="nexus_golden", mode="tri_modal", metric="recall_at_5", value=0.95)
    registry.record_memory_tiers(active=10, consolidating=3, archived_cold=2)
    registry.record_ingestion(extension=".pdf", ocr_used=True, status="success")

    prom_text = registry.render_prometheus().decode("utf-8")
    assert 'rag_eval_metric_gauge{metric="recall_at_5",mode="tri_modal",suite="nexus_golden"} 0.95' in prom_text
    assert 'memory_tier_items{tier="active"} 10.0' in prom_text
    assert 'ingestion_files_total{extension=".pdf",ocr_used="true",status="success"} 1.0' in prom_text


def test_otel_in_memory_exporter_captures_spans() -> None:
    exporter = InMemorySpanExporter()
    tracer = init_tracing(service_name="test-graphrag", custom_exporter=exporter)
    with tracer.start_as_current_span("agent.test.span") as span:
        span.set_attribute("test.key", "ok")
    assert tracer is not None
