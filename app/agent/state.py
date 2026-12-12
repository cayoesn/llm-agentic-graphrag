"""Typed LangGraph state and output schemas for the Agentic GraphRAG workflow."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.memory.models import MemoryContext, UserProfile
from app.observability.telemetry import TurnTelemetry, TurnTelemetrySummary
from app.rag.models import RetrievalMode, RetrievalResult

RouteDecision = Literal["memory_only", "hybrid_rag", "tri_modal_graphrag"]


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_file: str
    archive_path: str | None = None
    page_number: int = 1
    label: str
    excerpt: str
    ocr_used: bool = False
    channels: list[str] = Field(default_factory=list)


class AgentTurnResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    route_decision: RouteDecision
    memory_used: bool = False
    recalled_memories: list[str] = Field(default_factory=list)
    user_profile: UserProfile | None = None
    graph_entities: list[str] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)
    faithfulness_score: float = 1.0
    telemetry: TurnTelemetrySummary


class AgentGraphState(TypedDict, total=False):
    user_id: str
    session_id: str
    query: str
    sanitized_query: str
    pii_token_map: dict[str, str]
    forced_mode: RetrievalMode | None
    memory_context: MemoryContext
    route_decision: RouteDecision
    retrieval_result: RetrievalResult | None
    citations: list[Citation]
    answer: str
    faithfulness_score: float
    telemetry: TurnTelemetry
