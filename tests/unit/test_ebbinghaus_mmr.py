"""Unit tests for Ebbinghaus Forgetting Curve boundary conditions and SIMD NumPy MMR diversification."""

from datetime import UTC, datetime, timedelta

from app.memory.ebbinghaus import EbbinghausForgettingEngine
from app.memory.mmr import MMRReranker
from app.memory.models import LongTermMemoryItem


def test_ebbinghaus_boundaries_and_tri_tier_consolidation() -> None:
    engine = EbbinghausForgettingEngine(cold_threshold=0.20, consolidation_threshold=0.50, alpha=0.0)
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)

    # Zero / negative elapsed time must clamp cleanly to 1.0
    fresh = LongTermMemoryItem(
        id="m-fresh",
        user_id="u1",
        content="Fresh memory",
        strength=10.0,
        importance=1.0,
        last_accessed_at=now + timedelta(minutes=5),
    )
    assert engine.calculate_retention(fresh, now=now) == 1.0

    # Zero strength must not raise ZeroDivisionError or NaN
    zero_s = LongTermMemoryItem(
        id="m-zero",
        user_id="u1",
        content="Zero strength",
        strength=0.0,
        importance=0.5,
        last_accessed_at=now - timedelta(hours=1),
    )
    assert 0.0 <= engine.calculate_retention(zero_s, now=now) < 0.20

    # Active (R >= 0.50), Consolidating (0.20 <= R < 0.50), Archived (< 0.20)
    active_item = LongTermMemoryItem(
        id="m-active", user_id="u1", content="Active", strength=10.0, importance=1.0, last_accessed_at=now - timedelta(hours=4)
    )
    cons_item = LongTermMemoryItem(
        id="m-cons", user_id="u1", content="Consolidating", strength=10.0, importance=1.0, last_accessed_at=now - timedelta(hours=10)
    )
    cold_item = LongTermMemoryItem(
        id="m-cold", user_id="u1", content="Cold", strength=10.0, importance=1.0, last_accessed_at=now - timedelta(hours=25)
    )
    global_rule = LongTermMemoryItem(
        id="m-global",
        user_id="u1",
        content="Always cite sources.",
        level="global_principle",
        strength=1.0,
        last_accessed_at=now - timedelta(days=90),
    )

    active, consolidating, archived = engine.consolidate_batch(
        [active_item, cons_item, cold_item, global_rule], now=now
    )
    assert {m.id for m in active} == {"m-active", "m-global"}
    assert [m.id for m in consolidating] == ["m-cons"]
    assert [m.id for m in archived] == ["m-cold"]

    # Spaced repetition reinforcement increases stability and restores retention
    reinforced = engine.reinforce(cons_item, boost_factor=1.5, now=now)
    assert reinforced.access_count == 2
    assert reinforced.strength == 15.0
    assert reinforced.status == "active"


def test_vectorized_mmr_penalizes_redundant_memories() -> None:
    mmr = MMRReranker(lambda_param=0.5)
    m1 = LongTermMemoryItem(id="1", user_id="u1", content="User likes Python", embedding=[1.0, 0.0, 0.0])
    m2_dup = LongTermMemoryItem(id="2", user_id="u1", content="User really likes Python", embedding=[0.99, 0.05, 0.0])
    m3_div = LongTermMemoryItem(id="3", user_id="u1", content="User leads SRE team", embedding=[0.0, 1.0, 0.0])

    selected = mmr.select([(0.95, 0.95, m1), (0.90, 0.90, m2_dup), (0.80, 0.80, m3_div)], limit=2)
    assert [m.id for m in selected] == ["1", "3"]
