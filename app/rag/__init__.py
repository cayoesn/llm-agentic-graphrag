"""OpenSearch hybrid search (BM25 + kNN), HyDE, Tri-Modal RRF, Min-Heap Reranker, and Compression."""

from app.rag.hyde import HyDEService
from app.rag.models import RankedDocument, RetrievalMode, RetrievalResult, SearchHit
from app.rag.opensearch_client import (
    HybridSearchStore,
    InMemoryHybridStore,
    OpenSearchHybridStore,
    build_hybrid_pipeline_body,
    build_index_mapping,
)
from app.rag.reranker import ContextualReranker
from app.rag.service import TriModalRAGService

__all__ = [
    "ContextualReranker",
    "HyDEService",
    "HybridSearchStore",
    "InMemoryHybridStore",
    "OpenSearchHybridStore",
    "RankedDocument",
    "RetrievalMode",
    "RetrievalResult",
    "SearchHit",
    "TriModalRAGService",
    "build_hybrid_pipeline_body",
    "build_index_mapping",
]
