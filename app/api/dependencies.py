"""Dependency Injection container supporting both live Docker services and hermetic test fakes."""

from dataclasses import dataclass

from redis.asyncio import Redis

from app.agent.graph import AgenticGraphRAGWorkflow
from app.config import Settings
from app.graph.neo4j_store import GraphStore, InMemoryGraphStore, Neo4jGraphStore
from app.graph.service import GraphRAGService
from app.guardrails.injection import PromptInjectionGuard
from app.guardrails.pii_vault import PIIVault
from app.ingestion.chunker import SemanticLayoutChunker
from app.ingestion.extractors import DocumentExtractorRegistry
from app.ingestion.ocr import RapidOCREngine
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.zip_guard import ZipSafetyGuard
from app.memory.ebbinghaus import EbbinghausForgettingEngine
from app.memory.long_term import (
    InMemoryLongTermMemoryStore,
    LongTermMemoryStore,
    PostgresLongTermMemoryStore,
)
from app.memory.service import CognitiveMemoryService
from app.memory.short_term import (
    InMemoryShortTermMemoryStore,
    RedisShortTermMemoryStore,
    ShortTermMemoryStore,
)
from app.observability.logging import get_logger
from app.observability.metrics import MetricsRegistry, metrics_registry
from app.providers.embeddings import DeterministicHashEmbedder, FastEmbedProvider
from app.providers.llm import GroundedFallbackLLM, OllamaLLMProvider, OpenAICompatLLMProvider
from app.providers.protocols import EmbeddingProvider, LLMProvider
from app.rag.hyde import HyDEService
from app.rag.opensearch_client import HybridSearchStore, InMemoryHybridStore, OpenSearchHybridStore
from app.rag.reranker import ContextualReranker
from app.rag.service import TriModalRAGService
from eval.runner import RAGEvaluationRunner

logger = get_logger("app.api.dependencies")


@dataclass
class AppContainer:
    settings: Settings
    registry: MetricsRegistry
    embedder: EmbeddingProvider
    llm_provider: LLMProvider
    search_store: HybridSearchStore
    graph_store: GraphStore
    short_term_store: ShortTermMemoryStore
    long_term_store: LongTermMemoryStore
    graph_service: GraphRAGService
    rag_service: TriModalRAGService
    memory_service: CognitiveMemoryService
    ingestion_pipeline: IngestionPipeline
    agent: AgenticGraphRAGWorkflow
    eval_runner: RAGEvaluationRunner
    queue_redis: Redis | None = None

    async def close(self) -> None:
        await self.search_store.close()
        await self.graph_store.close()
        await self.short_term_store.close()
        await self.long_term_store.close()
        if self.queue_redis is not None:
            await self.queue_redis.aclose()


async def build_container(
    settings: Settings,
    registry: MetricsRegistry | None = None,
) -> AppContainer:
    """Assemble all domain services, stores, and providers according to APP_ENV."""
    reg = registry or metrics_registry
    is_hermetic = settings.app_env in {"hermetic", "test"}

    # 1. Embedder & LLM Providers
    if is_hermetic or settings.embedding_provider == "deterministic":
        embedder: EmbeddingProvider = DeterministicHashEmbedder(dimension=settings.embedding_dimension)
    else:
        embedder = FastEmbedProvider(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )

    if is_hermetic or settings.llm_provider == "deterministic":
        llm_provider: LLMProvider = GroundedFallbackLLM()
    elif settings.llm_provider == "openai_compat" and settings.openai_api_key:
        llm_provider = OpenAICompatLLMProvider(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    else:
        llm_provider = OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    # 2. Persistence Stores
    queue_redis: Redis | None = None
    if is_hermetic:
        search_store: HybridSearchStore = InMemoryHybridStore()
        graph_store: GraphStore = InMemoryGraphStore()
        short_term_store: ShortTermMemoryStore = InMemoryShortTermMemoryStore(
            max_window=settings.short_term_window_size * 2
        )
        long_term_store: LongTermMemoryStore = InMemoryLongTermMemoryStore()
    else:
        search_store = OpenSearchHybridStore(
            url=settings.opensearch_url,
            index_name=settings.opensearch_index,
            pipeline_name=settings.opensearch_pipeline_name,
            embedding_dim=settings.embedding_dimension,
            timeout_seconds=settings.opensearch_timeout_seconds,
        )
        graph_store = Neo4jGraphStore(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password,
            timeout_seconds=settings.neo4j_timeout_seconds,
        )
        short_term_store = RedisShortTermMemoryStore(
            redis_url=settings.redis_url,
            max_window=settings.short_term_window_size * 2,
        )
        long_term_store = PostgresLongTermMemoryStore(database_url=settings.database_url)
        queue_redis = Redis.from_url(settings.redis_url, decode_responses=True)

        # Best-effort idempotent schema initialization on startup
        for name, init_coro in (
            ("opensearch", search_store.ensure_index()),
            ("neo4j", graph_store.ensure_constraints()),
            ("postgres", long_term_store.init_schema()),
        ):
            try:
                await init_coro
            except Exception as exc:
                logger.warning("store_init_deferred", store=name, error=str(exc))

    # 3. Domain Services
    pii_vault = PIIVault(registry=reg)
    injection_guard = PromptInjectionGuard(registry=reg)

    graph_service = GraphRAGService(store=graph_store, max_hops=2)
    rag_service = TriModalRAGService(
        search_store=search_store,
        embedder=embedder,
        hyde_service=HyDEService(llm_provider=llm_provider),
        reranker=ContextualReranker(rrf_k=settings.rrf_k),
        graph_retriever=graph_service,
        injection_guard=injection_guard,
        hyde_enabled=settings.hyde_enabled,
        hyde_timeout_seconds=settings.hyde_timeout_seconds,
        weights=(settings.bm25_weight, settings.knn_weight, settings.graph_weight),
    )

    ebbinghaus = EbbinghausForgettingEngine(
        cold_threshold=settings.ebbinghaus_cold_threshold,
        consolidation_threshold=settings.ebbinghaus_consolidation_threshold,
    )
    memory_service = CognitiveMemoryService(
        short_term_store=short_term_store,
        long_term_store=long_term_store,
        embedder=embedder,
        ebbinghaus=ebbinghaus,
        mmr_lambda=settings.mmr_lambda,
        short_term_window=settings.short_term_window_size,
        semantic_cache_threshold=settings.semantic_cache_threshold,
        registry=reg,
    )

    zip_guard = ZipSafetyGuard(
        max_files=settings.zip_max_files,
        max_uncompressed_bytes=settings.zip_max_uncompressed_mb * 1024 * 1024,
        max_compression_ratio=settings.zip_max_ratio,
        max_depth=settings.zip_max_depth,
    )
    extractor = DocumentExtractorRegistry(
        ocr_engine=RapidOCREngine(registry=reg),
        zip_guard=zip_guard,
        ocr_enabled=settings.ocr_enabled,
        registry=reg,
    )
    chunker = SemanticLayoutChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    ingestion_pipeline = IngestionPipeline(
        extractor=extractor,
        chunker=chunker,
        embedder=embedder,
        search_indexer=search_store,
        graph_indexer=graph_service,
        registry=reg,
    )

    agent = AgenticGraphRAGWorkflow(
        memory_service=memory_service,
        rag_service=rag_service,
        llm_provider=llm_provider,
        pii_vault=pii_vault,
        injection_guard=injection_guard,
        rerank_top_n=settings.rerank_top_n,
        registry=reg,
    )

    eval_runner = RAGEvaluationRunner(
        rag_service=rag_service,
        agent=agent,
        registry=reg,
    )

    return AppContainer(
        settings=settings,
        registry=reg,
        embedder=embedder,
        llm_provider=llm_provider,
        search_store=search_store,
        graph_store=graph_store,
        short_term_store=short_term_store,
        long_term_store=long_term_store,
        graph_service=graph_service,
        rag_service=rag_service,
        memory_service=memory_service,
        ingestion_pipeline=ingestion_pipeline,
        agent=agent,
        eval_runner=eval_runner,
        queue_redis=queue_redis,
    )
