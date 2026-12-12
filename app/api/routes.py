"""FastAPI REST & SSE endpoints for Ingestion, Chat, Memory, GraphRAG, Evaluation, Health, and Prometheus."""

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from app.api.dependencies import AppContainer
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    GraphEntitiesResponse,
    HealthReadyResponse,
    MemoryInspectionResponse,
)
from app.graph.models import GraphSubgraphResult
from app.ingestion.extractors import SUPPORTED_EXTENSIONS, UnsupportedFormatError
from app.ingestion.models import IngestionJobRecord, IngestionReport
from app.ingestion.zip_guard import ZipSecurityError
from app.memory.models import ConsolidationReport
from eval.runner import RAGEvalReport

router = APIRouter()


def _container(request: Request) -> AppContainer:
    return request.app.state.container  # type: ignore[no-any-return]


@router.get("/health/live", tags=["Health"])
async def health_live() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/health/ready", response_model=HealthReadyResponse, tags=["Health"])
async def health_ready(request: Request) -> HealthReadyResponse:
    c = _container(request)
    components = {
        "opensearch": await c.search_store.health_check(),
        "neo4j": await c.graph_store.health_check(),
        "redis": await c.short_term_store.health_check(),
        "postgres": await c.long_term_store.health_check(),
    }
    indexed = 0
    if components["opensearch"]:
        try:
            indexed = await c.search_store.count_documents()
        except Exception:
            indexed = 0
    overall = "ready" if all(components.values()) else "degraded"
    return HealthReadyResponse(
        status=overall,
        app_env=c.settings.app_env,
        components=components,
        indexed_chunks=indexed,
    )


@router.get("/metrics", tags=["Observability"])
async def prometheus_metrics(request: Request) -> Response:
    c = _container(request)
    return Response(
        content=c.registry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.post("/v1/ingest/upload", response_model=IngestionReport, tags=["Ingestion"])
async def ingest_upload(
    request: Request,
    file: UploadFile = File(...),
    sync: bool = Query(default=True, description="Process inline (true) or enqueue to Redis worker (false)"),
) -> IngestionReport:
    c = _container(request)
    filename = file.filename or "upload.bin"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if not sync and c.queue_redis is not None:
        job = c.ingestion_pipeline.register_job(filename=filename)
        payload = json.dumps(
            {
                "job_id": job.job_id,
                "filename": filename,
                "content_b64": base64.b64encode(content).decode("ascii"),
            }
        )
        await c.queue_redis.rpush(c.settings.ingestion_queue_key, payload)  # type: ignore[misc]
        await c.queue_redis.set(
            f"ingestion:status:{job.job_id}",
            json.dumps({"job_id": job.job_id, "filename": filename, "status": "queued"}),
            ex=86400,
        )
        return IngestionReport(job_id=job.job_id, status="queued")

    try:
        return await c.ingestion_pipeline.process_bytes(filename=filename, content=content)
    except ZipSecurityError as exc:
        raise HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)}) from exc
    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=415,
            detail={
                "message": str(exc),
                "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            },
        ) from exc


@router.get("/v1/ingest/jobs/{job_id}", response_model=IngestionJobRecord, tags=["Ingestion"])
async def get_ingestion_job(request: Request, job_id: str) -> IngestionJobRecord:
    c = _container(request)
    record = c.ingestion_pipeline.get_job(job_id)
    if record is not None:
        return record
    if c.queue_redis is not None:
        raw = await c.queue_redis.get(f"ingestion:status:{job_id}")
        if raw:
            data = json.loads(raw)
            report = IngestionReport.model_validate(data["report"]) if data.get("report") else None
            return IngestionJobRecord(
                job_id=job_id,
                filename=data.get("filename", "unknown"),
                status=data.get("status", "queued"),
                report=report,
            )
    raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")


@router.post("/v1/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    c = _container(request)
    result = await c.agent.run_turn(
        user_id=body.user_id,
        session_id=body.session_id,
        query=body.query,
        forced_mode=body.retrieval_mode,
    )
    return ChatResponse(
        answer=result.answer,
        citations=result.citations,
        route_decision=result.route_decision,
        memory_used=result.memory_used,
        recalled_memories=result.recalled_memories,
        user_profile=result.user_profile,
        graph_entities=result.graph_entities,
        graph_paths=result.graph_paths,
        community_summaries=result.community_summaries,
        faithfulness_score=result.faithfulness_score,
        telemetry_summary=result.telemetry,
    )


@router.post("/v1/chat/stream", tags=["Agent"])
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    c = _container(request)
    result = await c.agent.run_turn(
        user_id=body.user_id,
        session_id=body.session_id,
        query=body.query,
        forced_mode=body.retrieval_mode,
    )

    async def _event_generator() -> AsyncIterator[str]:
        yield f"event: route\ndata: {json.dumps({'route': result.route_decision, 'trace_id': result.telemetry.trace_id})}\n\n"
        words = result.answer.split(" ")
        for i in range(0, len(words), 6):
            chunk = " ".join(words[i : i + 6]) + (" " if i + 6 < len(words) else "")
            yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
        done_payload: dict[str, Any] = {
            "citations": [cit.model_dump() for cit in result.citations],
            "faithfulness_score": result.faithfulness_score,
            "telemetry_summary": result.telemetry.model_dump(),
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@router.get("/v1/memory/{user_id}", response_model=MemoryInspectionResponse, tags=["Memory"])
async def inspect_memory(
    request: Request,
    user_id: str,
    session_id: str = Query(default="default"),
    include_archived: bool = Query(default=True),
) -> MemoryInspectionResponse:
    c = _container(request)
    st_turns = await c.short_term_store.get_recent_turns(user_id=user_id, session_id=session_id, limit=20)
    lt_items = await c.long_term_store.list_memories(user_id=user_id, include_archived=include_archived)
    profile = await c.long_term_store.get_profile(user_id=user_id)

    tier_counts = {"active": 0, "consolidating": 0, "archived_cold": 0}
    for item in lt_items:
        item.retention = c.memory_service.ebbinghaus.calculate_retention(item)
        tier_counts[item.status] = tier_counts.get(item.status, 0) + 1

    return MemoryInspectionResponse(
        user_id=user_id,
        session_id=session_id,
        short_term_turns=st_turns,
        long_term_memories=lt_items,
        user_profile=profile,
        tier_counts=tier_counts,
    )


@router.post("/v1/memory/{user_id}/consolidate", response_model=ConsolidationReport, tags=["Memory"])
async def consolidate_memory(request: Request, user_id: str) -> ConsolidationReport:
    c = _container(request)
    return await c.memory_service.consolidate_user_memories(user_id=user_id)


@router.get("/v1/graph/entities", response_model=GraphEntitiesResponse, tags=["GraphRAG"])
async def list_graph_entities(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> GraphEntitiesResponse:
    c = _container(request)
    entities = await c.graph_service.list_entities(limit=limit)
    return GraphEntitiesResponse(count=len(entities), entities=entities)


@router.get("/v1/graph/subgraph", response_model=GraphSubgraphResult, tags=["GraphRAG"])
async def query_graph_subgraph(
    request: Request,
    query: str = Query(min_length=2, max_length=500),
    limit: int = Query(default=10, ge=1, le=50),
) -> GraphSubgraphResult:
    c = _container(request)
    return await c.graph_service.retrieve_subgraph(query=query, limit=limit)


@router.post("/v1/eval/run", response_model=RAGEvalReport, tags=["Evaluation"])
async def run_rag_evaluation(request: Request) -> RAGEvalReport:
    c = _container(request)
    return await c.eval_runner.run()
