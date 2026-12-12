"""Asynchronous HyDE (Hypothetical Document Embeddings) with timeout-safe deterministic fallback."""

import asyncio
import re

from app.providers.protocols import LLMProvider

_KEYWORD_RE = re.compile(r"\b[a-zA-ZÀ-ÿ0-9_-]{3,}\b")


class HyDEService:
    """Projects sparse user queries into hypothetical target passages before dense retrieval."""

    def __init__(self, llm_provider: LLMProvider | None = None) -> None:
        self.llm_provider = llm_provider

    def expand_deterministic(self, query: str, domain: str = "technical") -> str:
        cleaned = query.strip()
        if not cleaned:
            return ""
        keywords = list(dict.fromkeys(_KEYWORD_RE.findall(cleaned.lower())))
        summary = ", ".join(keywords[:8]) if keywords else cleaned
        if domain == "technical":
            return (
                f"{cleaned}\n"
                f"Technical architecture specification, policies, error codes, SLAs, owners, and operational "
                f"procedures covering {summary}."
            )
        return f"{cleaned}\nAuthoritative policy summary and factual reference covering {summary}."

    async def expand_async(
        self,
        query: str,
        domain: str = "technical",
        timeout_seconds: float = 3.0,
    ) -> str:
        cleaned = query.strip()
        if not cleaned:
            return ""

        if self.llm_provider is not None:
            try:
                resp = await asyncio.wait_for(
                    self.llm_provider.generate(
                        system_prompt=(
                            "Write a concise 2-sentence factual passage that directly answers the question "
                            "as if excerpted from an internal technical or policy document. Keep exact codes and names."
                        ),
                        user_prompt=cleaned,
                        temperature=0.1,
                    ),
                    timeout=timeout_seconds,
                )
                if resp.text and not resp.fallback_used:
                    return f"{cleaned}\n{resp.text.strip()}"
            except Exception:
                pass

        return self.expand_deterministic(cleaned, domain=domain)
