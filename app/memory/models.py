"""Typed Pydantic v2 models for 3-tier Cognitive Memory (Short-Term + Long-Term + User Profile)."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MemoryTier = Literal["active", "consolidating", "archived_cold"]
MemoryLevel = Literal["episodic", "consolidated", "global_principle"]


class ShortTermTurn(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LongTermMemoryItem(BaseModel):
    id: str
    user_id: str
    content: str
    level: MemoryLevel = "episodic"
    embedding: list[float] = Field(default_factory=list)
    strength: float = Field(default=12.0, ge=0.0)
    access_count: int = Field(default=1, ge=1)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    retention: float = Field(default=1.0, ge=0.0, le=1.0)
    status: MemoryTier = "active"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class UserProfile(BaseModel):
    user_id: str
    name: str | None = None
    role: str | None = None
    preferences: list[str] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ConsolidationReport(BaseModel):
    user_id: str
    active_count: int
    consolidating_count: int
    archived_count: int
    promoted_insights: list[str] = Field(default_factory=list)


class MemoryContext(BaseModel):
    user_id: str
    session_id: str
    short_term_turns: list[ShortTermTurn] = Field(default_factory=list)
    recalled_long_term: list[LongTermMemoryItem] = Field(default_factory=list)
    user_profile: UserProfile | None = None
    semantic_cache_hit: bool = False
    cached_answer: str | None = None

    def format_for_prompt(self) -> str:
        sections: list[str] = []
        if self.user_profile:
            prof_parts: list[str] = []
            if self.user_profile.name:
                prof_parts.append(f"Name: {self.user_profile.name}")
            if self.user_profile.role:
                prof_parts.append(f"Role: {self.user_profile.role}")
            if self.user_profile.preferences:
                prof_parts.append(f"Preferences: {'; '.join(self.user_profile.preferences[:5])}")
            if self.user_profile.facts:
                prof_parts.append(f"Known Facts: {'; '.join(self.user_profile.facts[:5])}")
            if prof_parts:
                sections.append("User Profile: " + " | ".join(prof_parts))

        if self.recalled_long_term:
            lt_lines = [f"- [{m.level}|R={m.retention:.2f}] {m.content}" for m in self.recalled_long_term]
            sections.append("Long-Term Memories:\n" + "\n".join(lt_lines))

        if self.short_term_turns:
            st_lines = [f"- {t.role}: {t.content}" for t in self.short_term_turns[-6:]]
            sections.append("Recent Conversation:\n" + "\n".join(st_lines))

        return "\n\n".join(sections) if sections else "None"
