"""Protocols for embedding and LLM providers."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    provider: str
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    fallback_used: bool = False


class EmbeddingProvider(Protocol):
    """Async embedding provider protocol."""

    dimension: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    async def embed_query(self, query: str) -> list[float]:
        ...


class LLMProvider(Protocol):
    """Async text generation provider protocol."""

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        ...
