"""Typed Pydantic v2 models for Neo4j GraphRAG entities, relations, communities, and subgraphs."""

from pydantic import BaseModel, ConfigDict, Field


class Entity(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    normalized_name: str
    entity_type: str = "CONCEPT"
    description: str = ""


class Relation(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    relation_type: str = "RELATES_TO"
    chunk_id: str
    weight: float = 1.0


class Community(BaseModel):
    model_config = ConfigDict(frozen=True)

    community_id: str
    entities: list[str] = Field(default_factory=list)
    summary: str = ""


class GraphExtraction(BaseModel):
    model_config = ConfigDict(frozen=True)

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


class GraphSubgraphResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    matched_entities: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)
    hops_traversed: int = 0
