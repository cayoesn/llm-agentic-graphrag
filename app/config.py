"""Application configuration loaded via Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, immutable-friendly runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_env: Literal["live", "hermetic", "test"] = "live"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # OpenSearch (Apache 2.0 Hybrid Search)
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "knowledge_chunks"
    opensearch_pipeline_name: str = "hybrid_rrf_pipeline"
    opensearch_timeout_seconds: float = Field(default=10.0, gt=0.0)

    # Neo4j Community (GraphRAG)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphrag_secret"
    neo4j_timeout_seconds: float = Field(default=8.0, gt=0.0)

    # PostgreSQL (Long-Term Memory & Job Tracking)
    database_url: str = "postgresql+asyncpg://agent:agent_secret@localhost:5432/agentic_graphrag"

    # Redis (Short-Term Working Memory, Semantic Cache & Queue)
    redis_url: str = "redis://localhost:6379/0"
    ingestion_queue_key: str = "ingestion:jobs"

    # Providers
    llm_provider: Literal["ollama", "openai_compat", "deterministic"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_timeout_seconds: float = Field(default=45.0, gt=0.0)

    embedding_provider: Literal["fastembed", "deterministic"] = "fastembed"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dimension: int = Field(default=384, ge=32, le=4096)

    # Ingestion & OCR
    ocr_enabled: bool = True
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    zip_max_files: int = Field(default=50, ge=1, le=500)
    zip_max_uncompressed_mb: int = Field(default=50, ge=1, le=500)
    zip_max_ratio: float = Field(default=100.0, gt=1.0)
    zip_max_depth: int = Field(default=3, ge=1, le=10)

    # RAG & Reranking
    rrf_k: int = Field(default=60, ge=1)
    hyde_enabled: bool = True
    hyde_timeout_seconds: float = Field(default=3.0, gt=0.1)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    knn_weight: float = Field(default=1.0, ge=0.0)
    graph_weight: float = Field(default=0.9, ge=0.0)

    # Cognitive Memory (Ebbinghaus + MMR)
    ebbinghaus_cold_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    ebbinghaus_consolidation_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=0.60, ge=0.0, le=1.0)
    short_term_window_size: int = Field(default=10, ge=1, le=100)
    semantic_cache_threshold: float = Field(default=0.94, ge=0.5, le=1.0)

    # Observability
    otel_service_name: str = "llm-agentic-graphrag"
    phoenix_otlp_endpoint: str = "http://localhost:6006/v1/traces"
    enable_otel_export: bool = True

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info: object) -> int:
        data = getattr(info, "data", {})
        chunk_size = data.get("chunk_size", 800)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        return value

    @field_validator("ebbinghaus_consolidation_threshold")
    @classmethod
    def validate_ebbinghaus_thresholds(cls, value: float, info: object) -> float:
        data = getattr(info, "data", {})
        cold = data.get("ebbinghaus_cold_threshold", 0.20)
        if value <= cold:
            raise ValueError("ebbinghaus_consolidation_threshold must exceed ebbinghaus_cold_threshold")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
