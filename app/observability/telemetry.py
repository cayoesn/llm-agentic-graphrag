"""Per-turn execution telemetry collector uniting OTel spans, Prometheus metrics, and API payload."""

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, ConfigDict, Field

from app.observability.metrics import MetricsRegistry, metrics_registry
from app.observability.tracing import current_trace_id_hex, get_tracer


class TurnTelemetrySummary(BaseModel):
    """Audit-grade resource usage summary returned on every /v1/chat response."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    route_decision: str
    resources_activated: list[str] = Field(default_factory=list)
    short_term_turns_loaded: int = 0
    long_term_memories_recalled: int = 0
    long_term_memories_written: int = 0
    ebbinghaus_memories_reinforced: int = 0
    semantic_cache_hit: bool = False
    hyde_used: bool = False
    opensearch_bm25_hits: int = 0
    opensearch_knn_hits: int = 0
    graphrag_entities_matched: int = 0
    graphrag_hops_traversed: int = 0
    reranker_candidates_in: int = 0
    reranker_candidates_out: int = 0
    citations_count: int = 0
    faithfulness_score: float = 1.0
    pii_redacted_count: int = 0
    injection_flagged: bool = False
    degraded_components: list[str] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


class TurnTelemetry:
    """Mutable per-turn telemetry accumulator flushed to OTel, Prometheus, and response schema."""

    def __init__(self, registry: MetricsRegistry | None = None) -> None:
        self._registry = registry or metrics_registry
        self._tracer = get_tracer("llm-agentic-graphrag.agent")
        self._started_at = time.perf_counter()

        raw_trace = current_trace_id_hex()
        self.trace_id: str = raw_trace if raw_trace != "0" * 32 else uuid.uuid4().hex
        self.route_decision: str = "tri_modal_graphrag"
        self.resources_activated: list[str] = []
        self.short_term_turns_loaded: int = 0
        self.long_term_memories_recalled: int = 0
        self.long_term_memories_written: int = 0
        self.ebbinghaus_memories_reinforced: int = 0
        self.semantic_cache_hit: bool = False
        self.hyde_used: bool = False
        self.opensearch_bm25_hits: int = 0
        self.opensearch_knn_hits: int = 0
        self.graphrag_entities_matched: int = 0
        self.graphrag_hops_traversed: int = 0
        self.reranker_candidates_in: int = 0
        self.reranker_candidates_out: int = 0
        self.citations_count: int = 0
        self.faithfulness_score: float = 1.0
        self.pii_redacted_count: int = 0
        self.injection_flagged: bool = False
        self.degraded_components: list[str] = []
        self.stage_latencies_ms: dict[str, float] = {}

    def mark_resource(self, resource: str, outcome: str = "hit") -> None:
        """Record activation of an agent subsystem (memory, bm25, knn, graphrag, hyde, reranker)."""
        if resource not in self.resources_activated:
            self.resources_activated.append(resource)
        self._registry.record_resource(resource=resource, outcome=outcome)

    def mark_degraded(self, component: str) -> None:
        """Record graceful degradation of a downstream store or provider."""
        if component not in self.degraded_components:
            self.degraded_components.append(component)
        self._registry.record_resource(resource=component, outcome="degraded")

    @contextmanager
    def stage(self, name: str, attributes: dict[str, str | int | float | bool] | None = None) -> Iterator[None]:
        """Measure stage latency and wrap execution in an OpenTelemetry span."""
        t0 = time.perf_counter()
        with self._tracer.start_as_current_span(name) as span:
            if attributes:
                for key, val in attributes.items():
                    span.set_attribute(key, val)
            if span.get_span_context().is_valid:
                self.trace_id = f"{span.get_span_context().trace_id:032x}"
            try:
                yield
            finally:
                elapsed_sec = time.perf_counter() - t0
                elapsed_ms = round(elapsed_sec * 1000.0, 3)
                self.stage_latencies_ms[name] = round(
                    self.stage_latencies_ms.get(name, 0.0) + elapsed_ms, 3
                )
                span.set_attribute("stage.latency_ms", elapsed_ms)
                self._registry.record_stage_latency(stage=name, duration_seconds=elapsed_sec)

    def finalize(self) -> TurnTelemetrySummary:
        """Emit final turn metrics and return an immutable TurnTelemetrySummary."""
        total_ms = round((time.perf_counter() - self._started_at) * 1000.0, 3)
        self._registry.agent_turns_total.labels(
            route=self.route_decision,
            degraded=str(bool(self.degraded_components)).lower(),
        ).inc()
        self._registry.agent_faithfulness_score.observe(
            min(1.0, max(0.0, self.faithfulness_score))
        )
        return TurnTelemetrySummary(
            trace_id=self.trace_id,
            route_decision=self.route_decision,
            resources_activated=list(self.resources_activated),
            short_term_turns_loaded=self.short_term_turns_loaded,
            long_term_memories_recalled=self.long_term_memories_recalled,
            long_term_memories_written=self.long_term_memories_written,
            ebbinghaus_memories_reinforced=self.ebbinghaus_memories_reinforced,
            semantic_cache_hit=self.semantic_cache_hit,
            hyde_used=self.hyde_used,
            opensearch_bm25_hits=self.opensearch_bm25_hits,
            opensearch_knn_hits=self.opensearch_knn_hits,
            graphrag_entities_matched=self.graphrag_entities_matched,
            graphrag_hops_traversed=self.graphrag_hops_traversed,
            reranker_candidates_in=self.reranker_candidates_in,
            reranker_candidates_out=self.reranker_candidates_out,
            citations_count=self.citations_count,
            faithfulness_score=round(self.faithfulness_score, 4),
            pii_redacted_count=self.pii_redacted_count,
            injection_flagged=self.injection_flagged,
            degraded_components=list(self.degraded_components),
            stage_latencies_ms=dict(self.stage_latencies_ms),
            total_latency_ms=total_ms,
        )
