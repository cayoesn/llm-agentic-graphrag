"""FastAPI application entrypoint with OpenTelemetry/Phoenix initialization and graceful lifecycle."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.dependencies import build_container
from app.api.routes import router
from app.config import Settings, get_settings
from app.observability.logging import configure_logging
from app.observability.metrics import MetricsRegistry
from app.observability.tracing import init_tracing


def create_app(
    settings: Settings | None = None,
    registry: MetricsRegistry | None = None,
) -> FastAPI:
    """Application factory supporting both live Docker deployment and isolated test instances."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if cfg.app_env == "live":
            init_tracing(
                service_name=cfg.otel_service_name,
                otlp_endpoint=cfg.phoenix_otlp_endpoint,
                enable_export=cfg.enable_otel_export,
            )
        container = await build_container(cfg, registry=registry)
        application.state.container = container
        try:
            yield
        finally:
            await container.close()

    application = FastAPI(
        title="llm-agentic-graphrag — Tri-Modal GraphRAG, OCR & Cognitive Memory API",
        version="1.0.0",
        description=(
            "Enterprise 100% open-source conversational agent combining LangGraph, OpenSearch Hybrid Search "
            "(BM25 + HNSW kNN), Neo4j GraphRAG, Multi-Format ONNX OCR + Safe ZIP Ingestion, "
            "3-Tier Cognitive Memory (Ebbinghaus + SIMD MMR), Arize Phoenix OTel Tracing, and RAG Evaluation."
        ),
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
