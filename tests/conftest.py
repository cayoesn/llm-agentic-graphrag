"""Shared pytest fixtures for hermetic unit and integration tests."""

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.observability.metrics import MetricsRegistry


@pytest.fixture
async def hermetic_client() -> AsyncIterator[AsyncClient]:
    """Spin up the full FastAPI + LangGraph + OCR + GraphRAG + Memory stack hermetically."""
    settings = Settings(
        app_env="hermetic",
        embedding_provider="deterministic",
        llm_provider="deterministic",
        embedding_dimension=128,
        enable_otel_export=False,
    )
    registry = MetricsRegistry()
    app = create_app(settings=settings, registry=registry)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
