"""Typed Pydantic v2 models for hybrid and tri-modal RAG retrieval."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RetrievalMode = Literal["bm25_only", "vector_only", "hybrid", "tri_modal"]


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_file: str
    archive_path: str | None = None
    extension: str = ".txt"
    page_number: int = 1
    content: str
    score: float
    channel: Literal["bm25", "knn", "graph", "hybrid_native"]
    ocr_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def display_source(self) -> str:
        return self.archive_path or self.source_file


class RankedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_file: str
    archive_path: str | None = None
    page_number: int = 1
    content: str
    compressed_content: str
    original_score: float
    rrf_score: float
    rerank_score: float
    channels: list[str] = Field(default_factory=list)
    ocr_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        src = self.archive_path or self.source_file
        return f"{src}#p.{self.page_number}"


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    expanded_query: str
    mode: RetrievalMode
    bm25_hits: list[SearchHit] = Field(default_factory=list)
    knn_hits: list[SearchHit] = Field(default_factory=list)
    graph_hits: list[SearchHit] = Field(default_factory=list)
    ranked_documents: list[RankedDocument] = Field(default_factory=list)
    graph_entities: list[str] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)
    indirect_injection_detected: bool = False
