"""Unit tests for Neo4j/InMemory GraphRAG entity extraction, communities, and 2-hop cross-document retrieval."""

from app.graph.neo4j_store import InMemoryGraphStore
from app.graph.service import GraphRAGService
from app.ingestion.models import DocumentChunk


async def test_graphrag_two_hop_cross_document_retrieval_and_communities() -> None:
    store = InMemoryGraphStore()
    service = GraphRAGService(store=store, max_hops=2)

    chunks = [
        DocumentChunk(
            chunk_id="chunk-docA",
            doc_id="doc-A",
            source_file="contracts.docx",
            extension=".docx",
            page_number=1,
            chunk_index=0,
            content="AlphaCloud provides Kubernetes infrastructure for Project Helios.",
            sha256="sha-a",
        ),
        DocumentChunk(
            chunk_id="chunk-docB",
            doc_id="doc-B",
            source_file="roadmap.pptx",
            extension=".pptx",
            page_number=1,
            chunk_index=0,
            content="Marina Silva owns Project Helios and reports to Security Committee.",
            sha256="sha-b",
        ),
        DocumentChunk(
            chunk_id="chunk-docC",
            doc_id="doc-C",
            source_file="unrelated.md",
            extension=".md",
            page_number=1,
            chunk_index=0,
            content="Office Parking requires a green sticker.",
            sha256="sha-c",
        ),
    ]

    entities_count, relations_count = await service.index_chunks(chunks)
    assert entities_count >= 4
    assert relations_count >= 2

    # 2-hop query: AlphaCloud -> Project Helios -> Marina Silva (spans chunk-docA AND chunk-docB!)
    result = await service.retrieve_subgraph("Who manages the project hosted by AlphaCloud?")
    assert "AlphaCloud" in result.matched_entities
    assert "chunk-docA" in result.chunk_ids
    assert "chunk-docB" in result.chunk_ids
    assert result.hops_traversed >= 2
    assert len(result.community_summaries) >= 1

    entities = await service.list_entities(limit=10)
    names = [e["name"] for e in entities]
    assert "Project Helios" in names
