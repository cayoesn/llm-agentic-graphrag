"""Frozen Pydantic v2 request/response schemas for the FastAPI gateway."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agent.state import Citation, RouteDecision
from app.memory.models import LongTermMemoryItem, ShortTermTurn, UserProfile
from app.observability.telemetry import TurnTelemetrySummary
from app.rag.models import RetrievalMode


class ChatRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=4000)
    retrieval_mode: RetrievalMode | None = None


class ChatResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    route_decision: RouteDecision
    memory_used: bool
    recalled_memories: list[str] = Field(default_factory=list)
    user_profile: UserProfile | None = None
    graph_entities: list[str] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)
    faithfulness_score: float
    telemetry_summary: TurnTelemetrySummary


class MemoryInspectionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    session_id: str
    short_term_turns: list[ShortTermTurn] = Field(default_factory=list)
    long_term_memories: list[LongTermMemoryItem] = Field(default_factory=list)
    user_profile: UserProfile | None = None
    tier_counts: dict[str, int] = Field(default_factory=dict)


class GraphEntitiesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    count: int
    entities: list[dict[str, Any]] = Field(default_factory=list)


class HealthReadyResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    app_env: str
    components: dict[str, bool]
    indexed_chunks: int
