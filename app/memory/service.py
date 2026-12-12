"""CognitiveMemoryService unifying Short-Term Working Memory, Long-Term 3-Tier Memory, Ebbinghaus, and MMR."""

import re
import uuid
from datetime import UTC, datetime

from app.memory.ebbinghaus import EbbinghausForgettingEngine
from app.memory.long_term import LongTermMemoryStore
from app.memory.mmr import MemoryRanker, MMRReranker
from app.memory.models import (
    ConsolidationReport,
    LongTermMemoryItem,
    MemoryContext,
    ShortTermTurn,
    UserProfile,
)
from app.memory.short_term import ShortTermMemoryStore
from app.observability.metrics import MetricsRegistry, metrics_registry
from app.observability.telemetry import TurnTelemetry
from app.providers.protocols import EmbeddingProvider

_NAME_PATTERNS = (
    re.compile(r"\b(?:[Mm]eu nome [eé]|[Mm]e chamo|[Ss]ou o|[Ss]ou a)\s+([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+)?)"),
    re.compile(r"\b(?:[Mm]y name is|I am|I'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"),
)
_ROLE_PATTERNS = (
    re.compile(
        r"\b(?:trabalho como|atuo como|cargo de)\s+((?:engenheir|arquit|tech lead|gerente|analista|devops|sre|cientista|staff)[^.,;\n?]{0,45}?)(?=\s+e\s+(?:eu\s+)?prefiro|\s+and\s+i\b|[.,;\n?]|$)",
        re.I,
    ),
    re.compile(r"\b(?:i work as|my role is|i am a|i'm a)\s+([^.,;\n?]{3,50}?)(?=\s+and\s+i\b|[.,;\n?]|$)", re.I),
)
_PREF_PATTERNS = (
    re.compile(r"\b(?:eu prefiro|prefiro|gosto de|sempre responda|quero respostas)\s+([^.\n?]{4,120})", re.I),
    re.compile(r"\b(?:i prefer|please always|i like)\s+([^.\n?]{4,120})", re.I),
)


class CognitiveMemoryService:
    """Orchestrates short-term Redis memory, 3-tier PostgreSQL memory, Ebbinghaus decay, and SIMD MMR."""

    def __init__(
        self,
        short_term_store: ShortTermMemoryStore,
        long_term_store: LongTermMemoryStore,
        embedder: EmbeddingProvider,
        ebbinghaus: EbbinghausForgettingEngine | None = None,
        mmr_lambda: float = 0.60,
        short_term_window: int = 10,
        semantic_cache_threshold: float = 0.94,
        registry: MetricsRegistry | None = None,
    ) -> None:
        self.short_term = short_term_store
        self.long_term = long_term_store
        self.embedder = embedder
        self.ebbinghaus = ebbinghaus or EbbinghausForgettingEngine()
        self.ranker = MemoryRanker(ebbinghaus=self.ebbinghaus)
        self.mmr = MMRReranker(lambda_param=mmr_lambda)
        self.short_term_window = short_term_window
        self.semantic_cache_threshold = semantic_cache_threshold
        self._registry = registry or metrics_registry

    async def load_context(
        self,
        user_id: str,
        session_id: str,
        query: str,
        top_k_long_term: int = 5,
        check_semantic_cache: bool = False,
        telemetry: TurnTelemetry | None = None,
    ) -> MemoryContext:
        """Load short-term turns, user profile, and MMR-diversified long-term memories."""
        query_vec = await self.embedder.embed_query(query)

        # 1. Short-term session history (Redis)
        recent_turns: list[ShortTermTurn] = []
        cached_answer: str | None = None
        try:
            recent_turns = await self.short_term.get_recent_turns(
                user_id=user_id, session_id=session_id, limit=self.short_term_window
            )
            self._registry.record_memory_op("short_term", "read")
            if telemetry:
                telemetry.short_term_turns_loaded = len(recent_turns)
                telemetry.mark_resource("short_term_memory", "hit" if recent_turns else "miss")

            if check_semantic_cache:
                cached_answer = await self.short_term.lookup_semantic_cache(
                    user_id=user_id,
                    query_vector=query_vec,
                    threshold=self.semantic_cache_threshold,
                )
                if cached_answer and telemetry:
                    telemetry.semantic_cache_hit = True
                    telemetry.mark_resource("semantic_cache", "hit")
        except Exception:
            if telemetry:
                telemetry.mark_degraded("short_term_memory")

        # 2. Long-term hierarchical memories + User Profile (PostgreSQL)
        recalled: list[LongTermMemoryItem] = []
        profile: UserProfile | None = None
        try:
            all_memories = await self.long_term.list_memories(user_id=user_id, include_archived=False)
            profile = await self.long_term.get_profile(user_id=user_id)
            scored = self.ranker.score_candidates(query_vector=query_vec, memories=all_memories)
            recalled = self.mmr.select(scored_candidates=scored, limit=top_k_long_term)
            self._registry.record_memory_op("long_term", "read")
            if telemetry:
                telemetry.long_term_memories_recalled = len(recalled)
                has_lt = bool(recalled) or profile is not None
                telemetry.mark_resource("long_term_memory", "hit" if has_lt else "miss")
        except Exception:
            if telemetry:
                telemetry.mark_degraded("long_term_memory")

        return MemoryContext(
            user_id=user_id,
            session_id=session_id,
            short_term_turns=recent_turns,
            recalled_long_term=recalled,
            user_profile=profile,
            semantic_cache_hit=cached_answer is not None,
            cached_answer=cached_answer,
        )

    async def record_turn(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
        recalled_memories: list[LongTermMemoryItem],
        telemetry: TurnTelemetry | None = None,
    ) -> list[LongTermMemoryItem]:
        """Persist short-term turns, reinforce recalled memories (Ebbinghaus), and extract long-term facts."""
        now = datetime.now(UTC)

        # 1. Append to short-term sliding window
        try:
            await self.short_term.append_turn(
                user_id, session_id, ShortTermTurn(role="user", content=user_message, timestamp=now)
            )
            await self.short_term.append_turn(
                user_id, session_id, ShortTermTurn(role="assistant", content=assistant_message, timestamp=now)
            )
            self._registry.record_memory_op("short_term", "write", count=2)
        except Exception:
            if telemetry:
                telemetry.mark_degraded("short_term_memory")

        # 2. Reinforce recalled long-term memories (Ebbinghaus spaced repetition)
        reinforced_count = 0
        try:
            for mem in recalled_memories:
                if mem.user_id != user_id:
                    continue
                boosted = self.ebbinghaus.reinforce(mem, now=now)
                await self.long_term.upsert_memory(boosted)
                reinforced_count += 1
            if reinforced_count:
                self._registry.record_memory_op("long_term", "reinforce", count=reinforced_count)
                if telemetry:
                    telemetry.ebbinghaus_memories_reinforced = reinforced_count
        except Exception:
            if telemetry:
                telemetry.mark_degraded("long_term_memory")

        # 3. Extract durable episodic memories & update Level-2 UserProfile
        written: list[LongTermMemoryItem] = []
        try:
            facts_to_store, profile_updates = self._extract_user_facts(user_message)
            # Always keep substantial user utterances as episodic trace
            if not facts_to_store and len(user_message.strip()) >= 20:
                facts_to_store.append((f"User asked/mentioned: {user_message.strip()[:240]}", 0.55))

            if facts_to_store:
                vecs = await self.embedder.embed_documents([f[0] for f in facts_to_store])
                for (fact_text, importance), vec in zip(facts_to_store, vecs, strict=True):
                    item = LongTermMemoryItem(
                        id=f"mem-{uuid.uuid4().hex[:12]}",
                        user_id=user_id,
                        content=fact_text,
                        level="episodic",
                        embedding=vec,
                        strength=24.0 if importance >= 0.8 else 12.0,
                        importance=importance,
                        created_at=now,
                        last_accessed_at=now,
                        metadata={"session_id": session_id},
                    )
                    await self.long_term.upsert_memory(item)
                    written.append(item)

                self._registry.record_memory_op("long_term", "write", count=len(written))
                if telemetry:
                    telemetry.long_term_memories_written = len(written)

            if profile_updates:
                existing = await self.long_term.get_profile(user_id) or UserProfile(user_id=user_id)
                name_val = profile_updates.get("name")
                if isinstance(name_val, str) and name_val:
                    existing.name = name_val
                role_val = profile_updates.get("role")
                if isinstance(role_val, str) and role_val:
                    existing.role = role_val
                prefs_val = profile_updates.get("preferences")
                if isinstance(prefs_val, list):
                    for pref in prefs_val:
                        if isinstance(pref, str) and pref not in existing.preferences:
                            existing.preferences.append(pref)
                facts_val = profile_updates.get("facts")
                if isinstance(facts_val, list):
                    for fact in facts_val:
                        if isinstance(fact, str) and fact not in existing.facts:
                            existing.facts.append(fact)
                existing.updated_at = now
                await self.long_term.upsert_profile(existing)
        except Exception:
            if telemetry:
                telemetry.mark_degraded("long_term_memory")

        return written

    async def consolidate_user_memories(
        self,
        user_id: str,
        now: datetime | None = None,
    ) -> ConsolidationReport:
        """Execute Ebbinghaus tri-tier consolidation and promote fading episodic items into Level-2 insights."""
        current = now or datetime.now(UTC)
        items = await self.long_term.list_memories(user_id=user_id, include_archived=True)
        active, consolidating, archived = self.ebbinghaus.consolidate_batch(items, now=current)

        for item in (*active, *consolidating, *archived):
            await self.long_term.upsert_memory(item)

        promoted_insights: list[str] = []
        if len(consolidating) >= 2:
            summary_text = "Consolidated session insight: " + " | ".join(
                m.content[:100] for m in consolidating[:4]
            )
            vec = await self.embedder.embed_query(summary_text)
            insight = LongTermMemoryItem(
                id=f"mem-cons-{uuid.uuid4().hex[:10]}",
                user_id=user_id,
                content=summary_text,
                level="consolidated",
                embedding=vec,
                strength=48.0,
                importance=0.85,
                created_at=current,
                last_accessed_at=current,
            )
            await self.long_term.upsert_memory(insight)
            promoted_insights.append(summary_text)
            active.append(insight)

        self._registry.record_memory_op("long_term", "consolidate")
        self._registry.record_memory_tiers(
            active=len(active),
            consolidating=len(consolidating),
            archived_cold=len(archived),
        )
        return ConsolidationReport(
            user_id=user_id,
            active_count=len(active),
            consolidating_count=len(consolidating),
            archived_count=len(archived),
            promoted_insights=promoted_insights,
        )

    @staticmethod
    def _extract_user_facts(text: str) -> tuple[list[tuple[str, float]], dict[str, object]]:
        if "?" in text:
            return [], {}
        facts: list[tuple[str, float]] = []
        profile_updates: dict[str, object] = {}
        prefs: list[str] = []
        prof_facts: list[str] = []

        for pat in _NAME_PATTERNS:
            m = pat.search(text)
            if m:
                name = m.group(1).strip()
                profile_updates["name"] = name
                facts.append((f"User name is {name}.", 0.95))
                prof_facts.append(f"Name: {name}")
                break

        for pat in _ROLE_PATTERNS:
            m = pat.search(text)
            if m:
                role = m.group(1).strip()
                profile_updates["role"] = role
                facts.append((f"User role: {role}.", 0.90))
                prof_facts.append(f"Role: {role}")
                break

        for pat in _PREF_PATTERNS:
            m = pat.search(text)
            if m:
                pref = m.group(1).strip()
                prefs.append(pref)
                facts.append((f"User preference: {pref}.", 0.88))

        if prefs:
            profile_updates["preferences"] = prefs
        if prof_facts:
            profile_updates["facts"] = prof_facts

        return facts, profile_updates
