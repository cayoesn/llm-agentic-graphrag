"""Unit tests for the LangGraph conversational agent covering all routes, memory continuity, and citations."""

from app.agent.graph import AgenticGraphRAGWorkflow
from app.graph.neo4j_store import InMemoryGraphStore
from app.graph.service import GraphRAGService
from app.ingestion.models import DocumentChunk
from app.memory.long_term import InMemoryLongTermMemoryStore
from app.memory.service import CognitiveMemoryService
from app.memory.short_term import InMemoryShortTermMemoryStore
from app.providers.embeddings import DeterministicHashEmbedder
from app.providers.llm import GroundedFallbackLLM
from app.rag.opensearch_client import InMemoryHybridStore
from app.rag.service import TriModalRAGService


async def test_langgraph_agent_multi_turn_memory_rag_and_graphrag() -> None:
    embedder = DeterministicHashEmbedder(dimension=64)
    search_store = InMemoryHybridStore()
    graph_store = InMemoryGraphStore()
    graph_service = GraphRAGService(store=graph_store)

    chunks = [
        DocumentChunk(
            chunk_id="c-policy",
            doc_id="d-policy",
            source_file="architecture_policy.pdf",
            extension=".pdf",
            page_number=2,
            chunk_index=0,
            content="Error code NX-4091 requires regional failover within 15 seconds on Project Helios.",
            sha256="s1",
        ),
        DocumentChunk(
            chunk_id="c-owner",
            doc_id="d-owner",
            source_file="roadmap.pptx",
            extension=".pptx",
            page_number=1,
            chunk_index=0,
            content="Marina Silva owns Project Helios and reports to Security Committee.",
            sha256="s2",
        ),
    ]
    await search_store.index_chunks(chunks, await embedder.embed_documents([c.content for c in chunks]))
    await graph_service.index_chunks(chunks)

    memory = CognitiveMemoryService(
        short_term_store=InMemoryShortTermMemoryStore(),
        long_term_store=InMemoryLongTermMemoryStore(),
        embedder=embedder,
    )
    rag = TriModalRAGService(
        search_store=search_store,
        embedder=embedder,
        graph_retriever=graph_service,
    )
    agent = AgenticGraphRAGWorkflow(
        memory_service=memory,
        rag_service=rag,
        llm_provider=GroundedFallbackLLM(),
    )

    # Turn 1: User introduces themselves -> memory_only route & profile saved
    r1 = await agent.run_turn(
        user_id="cayo",
        session_id="s1",
        query="Meu nome é Cayo Eduardo e eu prefiro respostas curtas com citações.",
    )
    assert r1.route_decision == "memory_only"
    assert r1.telemetry.long_term_memories_written >= 2

    # Turn 2: Cross-document relational question -> tri_modal_graphrag route + citations + memory recalled
    r2 = await agent.run_turn(
        user_id="cayo",
        session_id="s1",
        query="Quem é o dono do Project Helios e qual o impacto do erro NX-4091?",
    )
    assert r2.route_decision == "tri_modal_graphrag"
    assert r2.memory_used is True
    assert len(r2.citations) >= 1
    assert any("architecture_policy.pdf" in c.source_file or "roadmap.pptx" in c.source_file for c in r2.citations)
    assert r2.faithfulness_score >= 0.7
    assert "opensearch_bm25" in r2.telemetry.resources_activated
    assert "opensearch_knn" in r2.telemetry.resources_activated
    assert "graphrag" in r2.telemetry.resources_activated
    assert "short_term_memory" in r2.telemetry.resources_activated
    assert "long_term_memory" in r2.telemetry.resources_activated

    # Turn 3: New session asking about stored preference -> long-term memory recall + Ebbinghaus reinforcement
    r3 = await agent.run_turn(
        user_id="cayo",
        session_id="s2_new_session",
        query="Qual é o meu nome e minhas preferências?",
    )
    assert r3.route_decision == "memory_only"
    assert r3.user_profile is not None
    assert r3.user_profile.name == "Cayo Eduardo"
    assert r3.telemetry.ebbinghaus_memories_reinforced >= 1
