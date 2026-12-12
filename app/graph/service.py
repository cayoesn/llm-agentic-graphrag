"""GraphRAG service coordinating entity/relation indexing, community detection, and multi-hop retrieval."""

from typing import Any

from app.graph.extractor import EntityRelationExtractor
from app.graph.models import Community, GraphSubgraphResult
from app.graph.neo4j_store import GraphStore
from app.ingestion.models import DocumentChunk


class GraphRAGService:
    """High-level GraphRAG orchestrator bridging IngestionPipeline and TriModalRAGService."""

    def __init__(
        self,
        store: GraphStore,
        extractor: EntityRelationExtractor | None = None,
        max_hops: int = 2,
    ) -> None:
        self.store = store
        self.extractor = extractor or EntityRelationExtractor()
        self.max_hops = max_hops

    async def index_chunks(self, chunks: list[DocumentChunk]) -> tuple[int, int]:
        """Extract entities & relations for every chunk, upsert into Neo4j, and refresh communities."""
        await self.store.ensure_constraints()
        unique_entities: set[str] = set()
        total_relations = 0

        for chunk in chunks:
            extracted = self.extractor.extract_from_chunk(chunk)
            if extracted.entities:
                await self.store.upsert_chunk_graph(
                    chunk=chunk,
                    entities=extracted.entities,
                    relations=extracted.relations,
                )
                for ent in extracted.entities:
                    unique_entities.add(ent.normalized_name)
                total_relations += len(extracted.relations)

        if unique_entities:
            await self.store.detect_communities()

        return len(unique_entities), total_relations

    async def retrieve_subgraph(self, query: str, limit: int = 8) -> GraphSubgraphResult:
        terms = self.extractor.extract_query_terms(query)
        return await self.store.query_subgraph(query_terms=terms, max_hops=self.max_hops, limit=limit)

    async def retrieve_for_query(
        self,
        query: str,
        limit: int = 8,
    ) -> tuple[list[str], list[str], list[str], list[str], int]:
        """Adapter method matching TriModalRAGService.GraphRetrieverProtocol."""
        res = await self.retrieve_subgraph(query=query, limit=limit)
        return (
            res.chunk_ids,
            res.matched_entities,
            res.paths,
            res.community_summaries,
            res.hops_traversed,
        )

    async def list_entities(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self.store.list_entities(limit=limit)

    async def refresh_communities(self) -> list[Community]:
        return await self.store.detect_communities()
