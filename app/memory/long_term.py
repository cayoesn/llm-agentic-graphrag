"""Long-Term 3-Tier Memory Store (PostgreSQL async SQLAlchemy + InMemory fake) with strict user_id isolation."""

from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import DateTime, Float, Integer, String, Text, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.memory.models import LongTermMemoryItem, UserProfile


class Base(DeclarativeBase):
    pass


class LongTermMemoryORM(Base):
    __tablename__ = "long_term_memories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    level: Mapped[str] = mapped_column(String(32), default="episodic", nullable=False)
    embedding: Mapped[list[float]] = mapped_column(JSONB, default=list, nullable=False)
    strength: Mapped[float] = mapped_column(Float, default=12.0, nullable=False)
    access_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)
    retention: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_accessed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict, nullable=False)


class UserProfileORM(Base):
    __tablename__ = "user_profiles"

    user_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    role: Mapped[str | None] = mapped_column(String(256), nullable=True)
    preferences: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    facts: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LongTermMemoryStore(Protocol):
    async def init_schema(self) -> None:
        ...

    async def upsert_memory(self, item: LongTermMemoryItem) -> None:
        ...

    async def list_memories(self, user_id: str, include_archived: bool = False) -> list[LongTermMemoryItem]:
        ...

    async def get_profile(self, user_id: str) -> UserProfile | None:
        ...

    async def upsert_profile(self, profile: UserProfile) -> None:
        ...

    async def health_check(self) -> bool:
        ...

    async def close(self) -> None:
        ...


class PostgresLongTermMemoryStore:
    """Production async PostgreSQL persistence for 3-tier cognitive memory and user profiles."""

    def __init__(self, database_url: str) -> None:
        self._engine: AsyncEngine = create_async_engine(database_url, pool_pre_ping=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    async def init_schema(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def upsert_memory(self, item: LongTermMemoryItem) -> None:
        async with self._session_factory() as session:
            row = await session.get(LongTermMemoryORM, item.id)
            if row is None:
                row = LongTermMemoryORM(
                    id=item.id,
                    user_id=item.user_id,
                    content=item.content,
                    level=item.level,
                    embedding=item.embedding,
                    strength=item.strength,
                    access_count=item.access_count,
                    importance=item.importance,
                    retention=item.retention,
                    status=item.status,
                    created_at=item.created_at,
                    last_accessed_at=item.last_accessed_at,
                    metadata_json=item.metadata,
                )
                session.add(row)
            else:
                row.content = item.content
                row.level = item.level
                row.embedding = item.embedding
                row.strength = item.strength
                row.access_count = item.access_count
                row.importance = item.importance
                row.retention = item.retention
                row.status = item.status
                row.last_accessed_at = item.last_accessed_at
                row.metadata_json = item.metadata
            await session.commit()

    async def list_memories(self, user_id: str, include_archived: bool = False) -> list[LongTermMemoryItem]:
        async with self._session_factory() as session:
            stmt = select(LongTermMemoryORM).where(LongTermMemoryORM.user_id == user_id)
            if not include_archived:
                stmt = stmt.where(LongTermMemoryORM.status != "archived_cold")
            res = await session.execute(stmt)
            rows = res.scalars().all()
            return [
                LongTermMemoryItem(
                    id=r.id,
                    user_id=r.user_id,
                    content=r.content,
                    level=r.level,  # type: ignore[arg-type]
                    embedding=list(r.embedding or []),
                    strength=r.strength,
                    access_count=r.access_count,
                    importance=r.importance,
                    retention=r.retention,
                    status=r.status,  # type: ignore[arg-type]
                    created_at=r.created_at,
                    last_accessed_at=r.last_accessed_at,
                    metadata=dict(r.metadata_json or {}),
                )
                for r in rows
            ]

    async def get_profile(self, user_id: str) -> UserProfile | None:
        async with self._session_factory() as session:
            row = await session.get(UserProfileORM, user_id)
            if row is None:
                return None
            return UserProfile(
                user_id=row.user_id,
                name=row.name,
                role=row.role,
                preferences=list(row.preferences or []),
                facts=list(row.facts or []),
                updated_at=row.updated_at,
            )

    async def upsert_profile(self, profile: UserProfile) -> None:
        async with self._session_factory() as session:
            row = await session.get(UserProfileORM, profile.user_id)
            if row is None:
                row = UserProfileORM(
                    user_id=profile.user_id,
                    name=profile.name,
                    role=profile.role,
                    preferences=profile.preferences,
                    facts=profile.facts,
                    updated_at=profile.updated_at,
                )
                session.add(row)
            else:
                row.name = profile.name
                row.role = profile.role
                row.preferences = profile.preferences
                row.facts = profile.facts
                row.updated_at = datetime.now(UTC)
            await session.commit()

    async def health_check(self) -> bool:
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._engine.dispose()


class InMemoryLongTermMemoryStore:
    """Hermetic in-memory store with strict user_id tenant isolation."""

    def __init__(self) -> None:
        self._memories: dict[str, LongTermMemoryItem] = {}
        self._profiles: dict[str, UserProfile] = {}

    async def init_schema(self) -> None:
        return None

    async def upsert_memory(self, item: LongTermMemoryItem) -> None:
        self._memories[item.id] = item.model_copy(deep=True)

    async def list_memories(self, user_id: str, include_archived: bool = False) -> list[LongTermMemoryItem]:
        return [
            m.model_copy(deep=True)
            for m in self._memories.values()
            if m.user_id == user_id and (include_archived or m.status != "archived_cold")
        ]

    async def get_profile(self, user_id: str) -> UserProfile | None:
        prof = self._profiles.get(user_id)
        return prof.model_copy(deep=True) if prof else None

    async def upsert_profile(self, profile: UserProfile) -> None:
        self._profiles[profile.user_id] = profile.model_copy(deep=True)

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        return None
