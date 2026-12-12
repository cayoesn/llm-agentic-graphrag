"""Prometheus metrics registry segregating Memory, Hybrid RAG, GraphRAG, OCR, and Eval metrics."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class MetricsRegistry:
    """Encapsulated Prometheus metrics supporting isolated registries in tests."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.agent_resource_activations_total = Counter(
            "agent_resource_activations_total",
            "Total activations per cognitive/retrieval resource inside the agent",
            labelnames=("resource", "outcome"),
            registry=self.registry,
        )

        self.agent_stage_latency_seconds = Histogram(
            "agent_stage_latency_seconds",
            "Latency distribution of each agent and retrieval stage in seconds",
            labelnames=("stage",),
            buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0),
            registry=self.registry,
        )

        self.agent_turns_total = Counter(
            "agent_turns_total",
            "Total conversational turns processed by route decision",
            labelnames=("route", "degraded"),
            registry=self.registry,
        )

        self.agent_faithfulness_score = Histogram(
            "agent_faithfulness_score",
            "Distribution of inline atomic faithfulness scores [0, 1]",
            buckets=(0.1, 0.25, 0.5, 0.65, 0.75, 0.85, 0.95, 1.0),
            registry=self.registry,
        )

        self.memory_tier_items = Gauge(
            "memory_tier_items",
            "Number of long-term memory items per Ebbinghaus retention tier",
            labelnames=("tier",),
            registry=self.registry,
        )

        self.memory_operations_total = Counter(
            "memory_operations_total",
            "Short-term and long-term memory read/write/reinforce/consolidate operations",
            labelnames=("layer", "operation"),
            registry=self.registry,
        )

        self.ingestion_files_total = Counter(
            "ingestion_files_total",
            "Total documents ingested segregated by extension, OCR usage, and status",
            labelnames=("extension", "ocr_used", "status"),
            registry=self.registry,
        )

        self.ingestion_chunks_total = Counter(
            "ingestion_chunks_total",
            "Total semantic chunks indexed into OpenSearch and Neo4j",
            labelnames=("store",),
            registry=self.registry,
        )

        self.ocr_confidence_score = Histogram(
            "ocr_confidence_score",
            "OCR extraction confidence score distribution",
            buckets=(0.2, 0.4, 0.6, 0.75, 0.85, 0.9, 0.95, 1.0),
            registry=self.registry,
        )

        self.guardrail_events_total = Counter(
            "guardrail_events_total",
            "Security guardrail detections (PII redactions, direct/indirect prompt injections)",
            labelnames=("kind", "source"),
            registry=self.registry,
        )

        self.rag_eval_metric = Gauge(
            "rag_eval_metric_gauge",
            "Latest RAG evaluation benchmark metric value",
            labelnames=("suite", "mode", "metric"),
            registry=self.registry,
        )

    def record_resource(self, resource: str, outcome: str = "hit") -> None:
        self.agent_resource_activations_total.labels(resource=resource, outcome=outcome).inc()

    def record_stage_latency(self, stage: str, duration_seconds: float) -> None:
        self.agent_stage_latency_seconds.labels(stage=stage).observe(max(0.0, duration_seconds))

    def record_memory_op(self, layer: str, operation: str, count: int = 1) -> None:
        if count > 0:
            self.memory_operations_total.labels(layer=layer, operation=operation).inc(count)

    def record_memory_tiers(self, active: int, consolidating: int, archived_cold: int) -> None:
        self.memory_tier_items.labels(tier="active").set(active)
        self.memory_tier_items.labels(tier="consolidating").set(consolidating)
        self.memory_tier_items.labels(tier="archived_cold").set(archived_cold)

    def record_ingestion(self, extension: str, ocr_used: bool, status: str) -> None:
        self.ingestion_files_total.labels(
            extension=extension.lower(),
            ocr_used=str(ocr_used).lower(),
            status=status,
        ).inc()

    def record_eval_metric(self, suite: str, mode: str, metric: str, value: float) -> None:
        self.rag_eval_metric.labels(suite=suite, mode=mode, metric=metric).set(value)

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)


metrics_registry = MetricsRegistry()
