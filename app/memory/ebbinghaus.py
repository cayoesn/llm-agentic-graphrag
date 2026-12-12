"""Ebbinghaus Forgetting Curve Engine with Spaced-Repetition Reinforcement and O(N) Tri-Tier Pruning."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from app.memory.models import LongTermMemoryItem


class EbbinghausForgettingEngine:
    """Models temporal memory retention via R(t) = exp(-t / S_eff).

    Tri-tier classification:
        - ACTIVE:        R >= consolidation_threshold (default 0.50)
        - CONSOLIDATING: cold_threshold <= R < consolidation_threshold (0.20 <= R < 0.50)
        - ARCHIVED_COLD: R < cold_threshold (default 0.20)
    """

    def __init__(
        self,
        cold_threshold: float = 0.20,
        consolidation_threshold: float = 0.50,
        alpha: float = 0.35,
    ) -> None:
        self.cold_threshold = cold_threshold
        self.consolidation_threshold = consolidation_threshold
        self.alpha = alpha

    def calculate_retention(
        self,
        item: LongTermMemoryItem,
        now: datetime | None = None,
    ) -> float:
        """Compute bounded retention score R in [0.0, 1.0], safe for t <= 0 and S == 0."""
        current = now or datetime.now(UTC)
        last = item.last_accessed_at
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)

        elapsed_hours = (current - last).total_seconds() / 3600.0
        if elapsed_hours <= 0.0:
            return 1.0

        importance_factor = max(0.25, min(1.0, item.importance))
        effective_stability = max(
            0.1,
            item.strength * (1.0 + self.alpha * max(1, item.access_count)) * importance_factor,
        )
        retention = math.exp(-elapsed_hours / effective_stability)
        return round(min(1.0, max(0.0, retention)), 4)

    def reinforce(
        self,
        item: LongTermMemoryItem,
        boost_factor: float = 1.25,
        now: datetime | None = None,
    ) -> LongTermMemoryItem:
        """Apply spaced-repetition reinforcement upon recall."""
        current = now or datetime.now(UTC)
        item.access_count += 1
        item.strength = round(max(1.0, item.strength) * boost_factor, 3)
        item.last_accessed_at = current
        item.retention = 1.0
        item.status = "active"
        return item

    def consolidate_batch(
        self,
        items: Sequence[LongTermMemoryItem],
        now: datetime | None = None,
    ) -> tuple[list[LongTermMemoryItem], list[LongTermMemoryItem], list[LongTermMemoryItem]]:
        """Partition memories into (active, consolidating, archived_cold) in linear O(N) time."""
        current = now or datetime.now(UTC)
        active: list[LongTermMemoryItem] = []
        consolidating: list[LongTermMemoryItem] = []
        archived: list[LongTermMemoryItem] = []

        for item in items:
            # Global behavioral principles are protected from cold archival
            if item.level == "global_principle":
                item.retention = 1.0
                item.status = "active"
                active.append(item)
                continue

            r = self.calculate_retention(item, now=current)
            item.retention = r
            if r < self.cold_threshold:
                item.status = "archived_cold"
                archived.append(item)
            elif r < self.consolidation_threshold:
                item.status = "consolidating"
                consolidating.append(item)
            else:
                item.status = "active"
                active.append(item)

        return active, consolidating, archived
