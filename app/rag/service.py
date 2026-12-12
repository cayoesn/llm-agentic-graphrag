"""Unified Tri-Modal RAG Service fusing OpenSearch (BM25 + HNSW kNN), Neo4j GraphRAG, HyDE, and Reranking."""

import asyncio
from typing import Protocol

from app.guardrails.injection import PromptInjectionGuard
from app.observability.telemetry import TurnTelemetry
from app.providers.protocols import EmbeddingProvider
from app.rag.hyde import HyDEService
from app.rag.models import RetrievalMode, RetrievalResult, SearchHit
from app.rag.opensearch_client import HybridSearchStore
from app.rag.reranker import ContextualReranker


class GraphRetrieverProtocol(Protocol):
    """Decoupled interface for GraphRAG retrieval."""

    async def retrieve_for_query(
        self,
        query: str,
        limit: int = 8,
    ) -> tuple[list[str], list[str], list[str], list[str], int]:
        """Return (chunk_ids, matched_entities, paths, community_summaries, hops_traversed)."""
        ...


class TriModalRAGService:
    """Executes BM25-only, Vector-only, Hybrid (BM25+kNN), or Tri-Modal (BM25+kNN+GraphRAG) retrieval."""

    def __init__(
        self,
        search_store: HybridSearchStore,
        embedder: EmbeddingProvider,
        hyde_service: HyDEService | None = None,
        reranker: ContextualReranker | None = None,
        graph_retriever: GraphRetrieverProtocol | None = None,
        injection_guard: PromptInjectionGuard | None = None,
        hyde_enabled: bool = True,
        hyde_timeout_seconds: float = 3.0,
        weights: tuple[float, float, float] = (1.0, 1.0, 0.9),
    ) -> None:
        self.search_store = search_store
        self.embedder = embedder
        self.hyde_service = hyde_service or HyDEService()
        self.reranker = reranker or ContextualReranker()
        self.graph_retriever = graph_retriever
        self.injection_guard = injection_guard or PromptInjectionGuard()
        self.hyde_enabled = hyde_enabled
        self.hyde_timeout_seconds = hyde_timeout_seconds
        self.weights = weights

    async def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "tri_modal",
        top_k: int = 10,
        rerank_top_n: int = 5,
        telemetry: TurnTelemetry | None = None,
        use_llm_hyde: bool = True,
    ) -> RetrievalResult:
        """Run multi-channel retrieval with full telemetry and indirect prompt-injection sanitization."""
        expanded_query = query
        use_vector = mode in {"vector_only", "hybrid", "tri_modal"}
        use_bm25 = mode in {"bm25_only", "hybrid", "tri_modal"}
        use_graph = mode == "tri_modal" and self.graph_retriever is not None

        if use_vector and self.hyde_enabled:
            if telemetry:
                with telemetry.stage("agent.rag.hyde"):
                    expanded_query = (
                        await self.hyde_service.expand_async(query, timeout_seconds=self.hyde_timeout_seconds)
                        if use_llm_hyde
                        else self.hyde_service.expand_deterministic(query)
                    )
                    telemetry.hyde_used = True
                    telemetry.mark_resource("hyde")
            else:
                expanded_query = (
                    await self.hyde_service.expand_async(query, timeout_seconds=self.hyde_timeout_seconds)
                    if use_llm_hyde
                    else self.hyde_service.expand_deterministic(query)
                )

        async def _run_bm25() -> list[SearchHit]:
            if not use_bm25:
                return []
            try:
                if telemetry:
                    with telemetry.stage("agent.rag.opensearch.bm25"):
                        hits = await self.search_store.search_bm25(query, top_k=top_k)
                        telemetry.opensearch_bm25_hits = len(hits)
                        telemetry.mark_resource("opensearch_bm25", "hit" if hits else "miss")
                        return hits
                return await self.search_store.search_bm25(query, top_k=top_k)
            except Exception:
                if telemetry:
                    telemetry.mark_degraded("opensearch_bm25")
                return []

        async def _run_knn() -> list[SearchHit]:
            if not use_vector:
                return []
            try:
                if telemetry:
                    with telemetry.stage("agent.rag.opensearch.knn"):
                        vec = await self.embedder.embed_query(expanded_query)
                        hits = await self.search_store.search_knn(vec, top_k=top_k)
                        telemetry.opensearch_knn_hits = len(hits)
                        telemetry.mark_resource("opensearch_knn", "hit" if hits else "miss")
                        return hits
                vec = await self.embedder.embed_query(expanded_query)
                return await self.search_store.search_knn(vec, top_k=top_k)
            except Exception:
                if telemetry:
                    telemetry.mark_degraded("opensearch_knn")
                return []

        async def _run_graph() -> tuple[list[SearchHit], list[str], list[str], list[str]]:
            if not use_graph or self.graph_retriever is None:
                return [], [], [], []
            try:
                if telemetry:
                    with telemetry.stage("agent.rag.graphrag.traverse"):
                        cids, entities, paths, communities, hops = await self.graph_retriever.retrieve_for_query(
                            query, limit=top_k
                        )
                        hits = await self.search_store.get_chunks_by_ids(cids) if cids else []
                        telemetry.graphrag_entities_matched = len(entities)
                        telemetry.graphrag_hops_traversed = hops
                        telemetry.mark_resource("graphrag", "hit" if hits or entities else "miss")
                        return hits, entities, paths, communities
                cids, entities, paths, communities, _hops = await self.graph_retriever.retrieve_for_query(
                    query, limit=top_k
                )
                hits = await self.search_store.get_chunks_by_ids(cids) if cids else []
                return hits, entities, paths, communities
            except Exception:
                if telemetry:
                    telemetry.mark_degraded("graphrag")
                return [], [], [], []

        bm25_hits, knn_hits, graph_tuple = await asyncio.gather(
            _run_bm25(),
            _run_knn(),
            _run_graph(),
        )
        graph_hits, graph_entities, graph_paths, community_summaries = graph_tuple

        # Fuse and rerank
        if telemetry:
            with telemetry.stage("agent.rag.rerank_and_compress"):
                fused = self.reranker.tri_modal_rrf(
                    bm25_hits=bm25_hits,
                    knn_hits=knn_hits,
                    graph_hits=graph_hits,
                    weights=self.weights,
                    top_n=max(top_k, rerank_top_n * 2),
                )
                ranked = self.reranker.rerank(query=query, candidates=fused, top_n=rerank_top_n)
                telemetry.reranker_candidates_in = len(fused)
                telemetry.reranker_candidates_out = len(ranked)
                telemetry.mark_resource("reranker", "hit" if ranked else "miss")
        else:
            fused = self.reranker.tri_modal_rrf(
                bm25_hits=bm25_hits,
                knn_hits=knn_hits,
                graph_hits=graph_hits,
                weights=self.weights,
                top_n=max(top_k, rerank_top_n * 2),
            )
            ranked = self.reranker.rerank(query=query, candidates=fused, top_n=rerank_top_n)

        # Indirect prompt injection defense on retrieved document chunks
        indirect_flagged = False
        sanitized_ranked = []
        for doc in ranked:
            scan_full = self.injection_guard.scan(doc.content, source="document")
            scan_comp = self.injection_guard.scan(doc.compressed_content, source="document")
            if scan_full.flagged or scan_comp.flagged:
                indirect_flagged = True
                if telemetry:
                    telemetry.injection_flagged = True
                sanitized_ranked.append(
                    doc.model_copy(
                        update={
                            "content": scan_full.sanitized_text,
                            "compressed_content": scan_comp.sanitized_text,
                        }
                    )
                )
            else:
                sanitized_ranked.append(doc)

        return RetrievalResult(
            query=query,
            expanded_query=expanded_query,
            mode=mode,
            bm25_hits=bm25_hits,
            knn_hits=knn_hits,
            graph_hits=graph_hits,
            ranked_documents=sanitized_ranked,
            graph_entities=graph_entities,
            graph_paths=graph_paths,
            community_summaries=community_summaries,
            indirect_injection_detected=indirect_flagged,
        )
