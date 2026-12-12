"""End-to-end ingestion orchestrator: Extract (7+ formats/OCR/ZIP) -> Chunk -> Embed -> OpenSearch + Neo4j."""

import time
import uuid
from typing import Protocol

from app.ingestion.chunker import SemanticLayoutChunker
from app.ingestion.extractors import DocumentExtractorRegistry
from app.ingestion.models import DocumentChunk, IngestionJobRecord, IngestionReport
from app.observability.logging import get_logger
from app.observability.metrics import MetricsRegistry, metrics_registry
from app.observability.tracing import get_tracer

logger = get_logger("app.ingestion.pipeline")


class ChunkIndexer(Protocol):
    """Protocol implemented by OpenSearchHybridStore and InMemoryHybridStore."""

    async def index_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        ...


class GraphIndexer(Protocol):
    """Protocol implemented by GraphRAGService."""

    async def index_chunks(self, chunks: list[DocumentChunk]) -> tuple[int, int]:
        """Return (entities_count, relations_count)."""
        ...


class TextEmbedder(Protocol):
    """Protocol implemented by EmbeddingProvider."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...


class IngestionPipeline:
    """Coordinates document extraction, semantic chunking, embedding, OpenSearch indexing, and GraphRAG indexing."""

    def __init__(
        self,
        extractor: DocumentExtractorRegistry,
        chunker: SemanticLayoutChunker,
        embedder: TextEmbedder,
        search_indexer: ChunkIndexer,
        graph_indexer: GraphIndexer | None = None,
        registry: MetricsRegistry | None = None,
    ) -> None:
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.search_indexer = search_indexer
        self.graph_indexer = graph_indexer
        self._registry = registry or metrics_registry
        self._tracer = get_tracer("llm-agentic-graphrag.ingestion")
        self._jobs: dict[str, IngestionJobRecord] = {}

    def register_job(self, filename: str, job_id: str | None = None) -> IngestionJobRecord:
        jid = job_id or f"job-{uuid.uuid4().hex[:12]}"
        record = IngestionJobRecord(job_id=jid, filename=filename, status="queued")
        self._jobs[jid] = record
        return record

    def get_job(self, job_id: str) -> IngestionJobRecord | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[IngestionJobRecord]:
        return list(self._jobs.values())

    async def process_bytes(
        self,
        filename: str,
        content: bytes,
        job_id: str | None = None,
    ) -> IngestionReport:
        """Synchronously process a file or .zip archive through the full RAG + GraphRAG pipeline."""
        started = time.perf_counter()
        record = self.register_job(filename=filename, job_id=job_id)
        record.status = "processing"

        with self._tracer.start_as_current_span("ingestion.pipeline.process") as span:
            span.set_attribute("job.id", record.job_id)
            span.set_attribute("file.name", filename)

            try:
                documents = self.extractor.extract(filename=filename, content=content)
                all_chunks: list[DocumentChunk] = []
                total_dedup = 0
                ocr_files = 0
                extensions_seen: set[str] = set()

                for doc in documents:
                    extensions_seen.add(doc.extension)
                    if doc.ocr_used:
                        ocr_files += 1
                    chunks, dedup = self.chunker.chunk(doc)
                    all_chunks.extend(chunks)
                    total_dedup += dedup

                entities_count = 0
                relations_count = 0

                if all_chunks:
                    with self._tracer.start_as_current_span("ingestion.embed_and_index"):
                        vectors = await self.embedder.embed_documents([c.content for c in all_chunks])
                        await self.search_indexer.index_chunks(all_chunks, vectors)
                        self._registry.ingestion_chunks_total.labels(store="opensearch").inc(len(all_chunks))

                    if self.graph_indexer is not None:
                        with self._tracer.start_as_current_span("ingestion.graphrag.index"):
                            entities_count, relations_count = await self.graph_indexer.index_chunks(all_chunks)
                            self._registry.ingestion_chunks_total.labels(store="neo4j").inc(len(all_chunks))

                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                report = IngestionReport(
                    job_id=record.job_id,
                    status="completed",
                    files_processed=len(documents),
                    ocr_files_count=ocr_files,
                    chunks_created=len(all_chunks),
                    chunks_deduplicated=total_dedup,
                    entities_extracted=entities_count,
                    relations_extracted=relations_count,
                    extensions_seen=sorted(extensions_seen),
                    duration_ms=duration_ms,
                )
                record.status = "completed"
                record.report = report
                span.set_attribute("ingestion.chunks_created", len(all_chunks))
                span.set_attribute("ingestion.entities_extracted", entities_count)
                logger.info(
                    "ingestion_completed",
                    job_id=record.job_id,
                    filename=filename,
                    files_processed=len(documents),
                    ocr_files=ocr_files,
                    chunks_created=len(all_chunks),
                    entities=entities_count,
                    relations=relations_count,
                    duration_ms=duration_ms,
                )
                return report

            except Exception as exc:
                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                report = IngestionReport(
                    job_id=record.job_id,
                    status="failed",
                    failed_files=[filename],
                    error=str(exc),
                    duration_ms=duration_ms,
                )
                record.status = "failed"
                record.report = report
                logger.error("ingestion_failed", job_id=record.job_id, filename=filename, error=str(exc))
                raise
