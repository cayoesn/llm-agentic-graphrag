# Cognitive Memory Design — Short-Term, Long-Term, Ebbinghaus & SIMD MMR

## 1. Dual-Layer Memory Hierarchy

The agent maintains continuous user context across turns and sessions via two coordinated memory stores with **strict `user_id` tenant isolation**:

| Layer | Backing Store | Retention Scope | Purpose |
| :--- | :--- | :--- | :--- |
| **Short-Term (Working Memory)** | **Redis 7** | Active `(user_id, session_id)` sliding window + TTL | Immediate conversational continuity & $\mathcal{O}(1)$ LRU semantic cache |
| **Long-Term Level 1 (Episodic)** | **PostgreSQL 16** | Multi-session per `user_id` | Extracted user facts, preferences, and interaction traces with dense embeddings |
| **Long-Term Level 2 (Consolidated & Profile)** | **PostgreSQL 16** | Persistent per `user_id` | Structured `UserProfile` (`name`, `role`, `preferences`, `facts`) + consolidated session insights |
| **Long-Term Level 3 (Global Principles)** | **PostgreSQL 16** | Protected from archival | Persistent behavioral rules and domain invariants |

---

## 2. Ebbinghaus Forgetting Curve & Spaced Repetition

Every long-term memory item stores mnemonic stability $S$, access count $c$, importance $I \in [0, 1]$, and last access timestamp $t_0$. Retention $R(t) \in [0, 1]$ after $\Delta t$ elapsed hours is modeled as:

$$R(\Delta t) = e^{-\frac{\Delta t}{S_{\text{eff}}}}, \qquad S_{\text{eff}} = \max\!\left(0.1,\; S \cdot (1 + \alpha \cdot c) \cdot \max(0.25, I)\right)$$

### Spaced Repetition Reinforcement
Whenever a memory is recalled and used by the agent, `EbbinghausForgettingEngine.reinforce()` boosts its stability and resets recency:

$$c_{\text{new}} = c + 1, \qquad S_{\text{new}} = S \cdot \beta \quad (\beta = 1.25)$$

### Linear $\mathcal{O}(N)$ Tri-Tier Consolidation
Calling `POST /v1/memory/{user_id}/consolidate` partitions memories in a single linear pass:
- **`ACTIVE` ($R \ge 0.50$):** Kept hot for immediate recall.
- **`CONSOLIDATING` ($0.20 \le R < 0.50$):** Aggregated into Level-2 consolidated insights with higher base stability ($S = 48.0$).
- **`ARCHIVED_COLD` ($R < 0.20$):** Pruned from hot recall to protect prompt token budgets (Level-3 global principles remain protected).

---

## 3. Composite Ranking & Vectorized MMR Diversification

Before injecting long-term memories into the LangGraph prompt, `CognitiveMemoryService` applies a two-stage selection:

1. **Composite Score (`MemoryRanker`):**
   $$\text{Score}(m, q) = 0.50 \cdot \cos(v_m, v_q) + 0.30 \cdot R(m) + 0.20 \cdot I(m)$$
2. **Vectorized Maximal Marginal Relevance (`MMRReranker`):**
   $$\text{MMR} = \arg\max_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Score}(D_i, q) - (1 - \lambda) \max_{D_j \in S} \cos(v_{D_i}, v_{D_j}) \right]$$

Implemented using normalized NumPy embedding matrices (`np.matmul`) and $\mathcal{O}(1)$ boolean masking in $\mathcal{O}(K \cdot N)$ time, eliminating near-duplicate memories from wasting context window budget.
