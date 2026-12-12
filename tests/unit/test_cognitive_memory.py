"""Unit tests for CognitiveMemoryService (short/long term, profile extraction, consolidation, tenant isolation)."""

from datetime import UTC, datetime, timedelta

from app.memory.long_term import InMemoryLongTermMemoryStore
from app.memory.service import CognitiveMemoryService
from app.memory.short_term import InMemoryShortTermMemoryStore
from app.observability.telemetry import TurnTelemetry
from app.providers.embeddings import DeterministicHashEmbedder


async def test_cognitive_memory_profile_persistence_and_tenant_isolation() -> None:
    service = CognitiveMemoryService(
        short_term_store=InMemoryShortTermMemoryStore(),
        long_term_store=InMemoryLongTermMemoryStore(),
        embedder=DeterministicHashEmbedder(dimension=64),
    )

    t1 = TurnTelemetry()
    ctx1 = await service.load_context("user_a", "sess_1", "Olá!", telemetry=t1)
    assert ctx1.short_term_turns == []

    written = await service.record_turn(
        user_id="user_a",
        session_id="sess_1",
        user_message="Meu nome é Cayo Neves, trabalho como Staff AI Engineer e eu prefiro respostas objetivas com métricas.",
        assistant_message="Prazer, Cayo! Vou manter as respostas objetivas e com métricas.",
        recalled_memories=[],
        telemetry=t1,
    )
    assert len(written) >= 2
    assert t1.long_term_memories_written >= 2

    # Turn 2 for user_a in a BRAND NEW session -> long-term memory + profile must still be recalled!
    t2 = TurnTelemetry()
    ctx2 = await service.load_context("user_a", "sess_2_new_day", "Como eu prefiro receber respostas?", telemetry=t2)
    assert ctx2.user_profile is not None
    assert ctx2.user_profile.name == "Cayo Neves"
    assert len(ctx2.recalled_long_term) >= 1
    assert "long_term_memory" in t2.resources_activated

    # Strict tenant isolation: user_b must NEVER see user_a's memories or profile
    ctx_b = await service.load_context("user_b", "sess_1", "Qual o nome do usuário Cayo?")
    assert ctx_b.user_profile is None
    assert ctx_b.recalled_long_term == []
    assert ctx_b.short_term_turns == []

    # Consolidation promotes aging episodic memories
    future = datetime.now(UTC) + timedelta(hours=30)
    report = await service.consolidate_user_memories("user_a", now=future)
    assert report.active_count + report.consolidating_count + report.archived_count >= len(written)
