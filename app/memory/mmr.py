"""Composite MemoryRanker and SIMD NumPy Vectorized Maximal Marginal Relevance (MMR) O(K * N)."""

from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from app.memory.ebbinghaus import EbbinghausForgettingEngine
from app.memory.models import LongTermMemoryItem


class MemoryRanker:
    """Ranks long-term memories by semantic similarity + Ebbinghaus retention + importance."""

    def __init__(
        self,
        ebbinghaus: EbbinghausForgettingEngine | None = None,
        semantic_weight: float = 0.50,
        retention_weight: float = 0.30,
        importance_weight: float = 0.20,
    ) -> None:
        self.ebbinghaus = ebbinghaus or EbbinghausForgettingEngine()
        self.semantic_weight = semantic_weight
        self.retention_weight = retention_weight
        self.importance_weight = importance_weight

    def score_candidates(
        self,
        query_vector: list[float],
        memories: Sequence[LongTermMemoryItem],
        now: datetime | None = None,
    ) -> list[tuple[float, float, LongTermMemoryItem]]:
        """Return sorted list of (composite_score, semantic_sim, memory) excluding archived_cold."""
        if not memories:
            return []

        q_arr = np.array(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        current = now or datetime.now(UTC)
        scored: list[tuple[float, float, LongTermMemoryItem]] = []

        for mem in memories:
            if mem.status == "archived_cold":
                continue
            retention = self.ebbinghaus.calculate_retention(mem, now=current)
            mem.retention = retention

            sim = 0.0
            if mem.embedding and len(mem.embedding) == len(query_vector) and q_norm > 0.0:
                m_arr = np.array(mem.embedding, dtype=np.float32)
                m_norm = float(np.linalg.norm(m_arr))
                if m_norm > 0.0:
                    sim = max(0.0, float(np.dot(q_arr, m_arr / m_norm)))

            composite = (
                (self.semantic_weight * sim)
                + (self.retention_weight * retention)
                + (self.importance_weight * mem.importance)
            )
            scored.append((round(composite, 6), round(sim, 6), mem))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored


class MMRReranker:
    """SIMD NumPy Vectorized Maximal Marginal Relevance O(K * N) for redundant-free memory recall."""

    def __init__(self, lambda_param: float = 0.60) -> None:
        self.lambda_param = lambda_param

    def select(
        self,
        scored_candidates: Sequence[tuple[float, float, LongTermMemoryItem]],
        limit: int = 5,
    ) -> list[LongTermMemoryItem]:
        if not scored_candidates or limit <= 0:
            return []

        n = len(scored_candidates)
        if n <= 1 or limit == 1:
            return [scored_candidates[0][2]]

        first_vec = next((m.embedding for _c, _s, m in scored_candidates if m.embedding), None)
        if first_vec is None:
            return [m for _c, _s, m in scored_candidates[:limit]]

        dim = len(first_vec)
        emb_matrix = np.zeros((n, dim), dtype=np.float32)
        relevance = np.array([c_score for c_score, _s, _m in scored_candidates], dtype=np.float32)

        for idx, (_c, _s, mem) in enumerate(scored_candidates):
            if mem.embedding and len(mem.embedding) == dim:
                emb_matrix[idx] = mem.embedding

        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        emb_matrix = emb_matrix / norms

        selected_indices: list[int] = [0]
        unselected_mask = np.ones(n, dtype=bool)
        unselected_mask[0] = False

        target = min(limit, n)
        while len(selected_indices) < target and bool(np.any(unselected_mask)):
            unselected_idx = np.where(unselected_mask)[0]
            sub_embs = emb_matrix[unselected_idx]
            sel_embs = emb_matrix[selected_indices]

            # Vectorized pairwise cosine similarity (U x S)
            sim_matrix = np.matmul(sub_embs, sel_embs.T)
            max_sim_to_selected = np.max(sim_matrix, axis=1)

            mmr_scores = (
                self.lambda_param * relevance[unselected_idx]
                - (1.0 - self.lambda_param) * max_sim_to_selected
            )
            best_rel = int(np.argmax(mmr_scores))
            best_global = int(unselected_idx[best_rel])

            selected_indices.append(best_global)
            unselected_mask[best_global] = False

        return [scored_candidates[i][2] for i in selected_indices]
