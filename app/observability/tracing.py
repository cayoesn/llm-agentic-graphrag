"""OpenTelemetry tracing setup exporting OTLP spans to Arize Phoenix."""

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Tracer

_TRACER_INITIALIZED = False


def init_tracing(
    service_name: str = "llm-agentic-graphrag",
    otlp_endpoint: str | None = None,
    enable_export: bool = True,
    custom_exporter: SpanExporter | None = None,
) -> Tracer:
    """Initialize global OpenTelemetry TracerProvider with optional OTLP/Phoenix export."""
    global _TRACER_INITIALIZED
    if not _TRACER_INITIALIZED or custom_exporter is not None:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        if custom_exporter is not None:
            provider.add_span_processor(BatchSpanProcessor(custom_exporter))
        elif enable_export and otlp_endpoint:
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint, timeout=5)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True
    return trace.get_tracer(service_name)


def get_tracer(name: str = "llm-agentic-graphrag") -> Tracer:
    """Return an OpenTelemetry tracer for the requested component."""
    return trace.get_tracer(name)


def current_trace_id_hex() -> str:
    """Return current OTel trace_id in 32-char hex format, or fallback zeros if inactive."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return f"{ctx.trace_id:032x}"
    return "0" * 32
