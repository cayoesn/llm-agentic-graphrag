"""Asynchronous Redis-backed ingestion worker consuming queued upload jobs."""

import asyncio
import base64
import json
from typing import Any

from redis.asyncio import Redis

from app.config import get_settings
from app.observability.logging import configure_logging, get_logger
from app.observability.tracing import init_tracing

logger = get_logger("app.ingestion.worker")


async def run_worker_loop(
    redis_client: Redis,
    queue_key: str,
    pipeline: Any,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Continuously pop ingestion jobs from Redis and store completed reports back in Redis."""
    logger.info("ingestion_worker_started", queue_key=queue_key)
    while stop_event is None or not stop_event.is_set():
        item: Any = await redis_client.blpop([queue_key], timeout=2)  # type: ignore[misc]
        if not item:
            continue
        _key, raw_payload = item
        try:
            payload = json.loads(raw_payload)
            job_id = str(payload["job_id"])
            filename = str(payload["filename"])
            content = base64.b64decode(payload["content_b64"])

            await redis_client.set(
                f"ingestion:status:{job_id}",
                json.dumps({"job_id": job_id, "filename": filename, "status": "processing"}),
                ex=86400,
            )
            report = await pipeline.process_bytes(filename=filename, content=content, job_id=job_id)
            await redis_client.set(
                f"ingestion:status:{job_id}",
                json.dumps({"job_id": job_id, "filename": filename, "status": "completed", "report": report.model_dump()}),
                ex=86400,
            )
        except Exception as exc:
            logger.error("worker_job_failed", error=str(exc))
            if "job_id" in locals():
                await redis_client.set(
                    f"ingestion:status:{job_id}",
                    json.dumps({"job_id": job_id, "filename": filename, "status": "failed", "error": str(exc)}),
                    ex=86400,
                )


async def _main() -> None:
    from app.api.dependencies import build_container

    settings = get_settings()
    configure_logging(settings.log_level)
    init_tracing(
        service_name=f"{settings.otel_service_name}-worker",
        otlp_endpoint=settings.phoenix_otlp_endpoint,
        enable_export=settings.enable_otel_export,
    )
    container = await build_container(settings)
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await run_worker_loop(redis_client, settings.ingestion_queue_key, container.ingestion_pipeline)
    finally:
        await redis_client.aclose()
        await container.close()


if __name__ == "__main__":
    asyncio.run(_main())
