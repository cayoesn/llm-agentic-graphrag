"""Short-Term Working Memory (sliding session turns) and O(1) LRU + Cosine Semantic Cache."""

import json
from collections import OrderedDict
from typing import Protocol

import numpy as np
from redis.asyncio import Redis

from app.memory.models import ShortTermTurn


class ShortTermMemoryStore(Protocol):
    async def append_turn(self, user_id: str, session_id: str, turn: ShortTermTurn) -> None:
        ...

    async def get_recent_turns(self, user_id: str, session_id: str, limit: int = 10) -> list[ShortTermTurn]:
        ...

    async def lookup_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        threshold: float = 0.94,
    ) -> str | None:
        ...

    async def store_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        answer: str,
    ) -> None:
        ...

    async def health_check(self) -> bool:
        ...

    async def close(self) -> None:
        ...


class InMemoryShortTermMemoryStore:
    """Hermetic in-memory Redis equivalent with O(1) LRU semantic cache."""

    def __init__(self, max_window: int = 20, cache_capacity: int = 64) -> None:
        self.max_window = max_window
        self.cache_capacity = cache_capacity
        self._sessions: dict[tuple[str, str], list[ShortTermTurn]] = {}
        self._cache: dict[str, OrderedDict[int, tuple[np.ndarray, str]]] = {}
        self._seq = 0

    async def append_turn(self, user_id: str, session_id: str, turn: ShortTermTurn) -> None:
        key = (user_id, session_id)
        turns = self._sessions.setdefault(key, [])
        turns.append(turn)
        if len(turns) > self.max_window:
            self._sessions[key] = turns[-self.max_window :]

    async def get_recent_turns(self, user_id: str, session_id: str, limit: int = 10) -> list[ShortTermTurn]:
        turns = self._sessions.get((user_id, session_id), [])
        return list(turns[-limit:])

    async def lookup_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        threshold: float = 0.94,
    ) -> str | None:
        bucket = self._cache.get(user_id)
        if not bucket or not query_vector:
            return None
        q_arr = np.array(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return None
        q_arr = q_arr / q_norm

        best_key: int | None = None
        best_sim = -1.0
        best_ans: str | None = None
        for entry_id, (vec, ans) in bucket.items():
            if vec.shape == q_arr.shape:
                sim = float(np.dot(q_arr, vec))
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_key = entry_id
                    best_ans = ans
        if best_key is not None:
            bucket.move_to_end(best_key)
        return best_ans

    async def store_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        answer: str,
    ) -> None:
        if not query_vector or not answer:
            return
        arr = np.array(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return
        bucket = self._cache.setdefault(user_id, OrderedDict())
        self._seq += 1
        bucket[self._seq] = (arr / norm, answer)
        while len(bucket) > self.cache_capacity:
            bucket.popitem(last=False)

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisShortTermMemoryStore:
    """Production async Redis working memory and semantic cache with per-user tenant keys."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        max_window: int = 20,
        ttl_seconds: int = 86400,
        cache_capacity: int = 32,
    ) -> None:
        self.redis = Redis.from_url(redis_url, decode_responses=True)
        self.max_window = max_window
        self.ttl_seconds = ttl_seconds
        self.cache_capacity = cache_capacity

    @staticmethod
    def _session_key(user_id: str, session_id: str) -> str:
        return f"memory:short:{user_id}:{session_id}"

    @staticmethod
    def _cache_key(user_id: str) -> str:
        return f"memory:semcache:{user_id}"

    async def append_turn(self, user_id: str, session_id: str, turn: ShortTermTurn) -> None:
        key = self._session_key(user_id, session_id)
        await self.redis.rpush(key, turn.model_dump_json())  # type: ignore[misc]
        await self.redis.ltrim(key, -self.max_window, -1)  # type: ignore[misc]
        await self.redis.expire(key, self.ttl_seconds)

    async def get_recent_turns(self, user_id: str, session_id: str, limit: int = 10) -> list[ShortTermTurn]:
        key = self._session_key(user_id, session_id)
        raw_items = await self.redis.lrange(key, -limit, -1)  # type: ignore[misc]
        return [ShortTermTurn.model_validate_json(item) for item in raw_items]

    async def lookup_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        threshold: float = 0.94,
    ) -> str | None:
        if not query_vector:
            return None
        raw_entries = await self.redis.lrange(self._cache_key(user_id), 0, -1)  # type: ignore[misc]
        if not raw_entries:
            return None
        q_arr = np.array(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return None
        q_arr = q_arr / q_norm

        best_sim = -1.0
        best_answer: str | None = None
        for raw in raw_entries:
            try:
                entry = json.loads(raw)
                vec = np.array(entry["vector"], dtype=np.float32)
                if vec.shape == q_arr.shape:
                    sim = float(np.dot(q_arr, vec))
                    if sim >= threshold and sim > best_sim:
                        best_sim = sim
                        best_answer = str(entry["answer"])
            except Exception:
                continue
        return best_answer

    async def store_semantic_cache(
        self,
        user_id: str,
        query_vector: list[float],
        answer: str,
    ) -> None:
        if not query_vector or not answer:
            return
        arr = np.array(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return
        payload = json.dumps({"vector": (arr / norm).tolist(), "answer": answer})
        key = self._cache_key(user_id)
        await self.redis.lpush(key, payload)  # type: ignore[misc]
        await self.redis.ltrim(key, 0, self.cache_capacity - 1)  # type: ignore[misc]
        await self.redis.expire(key, self.ttl_seconds)

    async def health_check(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self.redis.aclose()
