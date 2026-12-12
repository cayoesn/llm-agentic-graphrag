"""LLM providers (Ollama local CPU, OpenAI-compatible, and grounded deterministic fallback)."""

import re

import httpx

from app.providers.protocols import LLMResponse

_CITATION_BLOCK_RE = re.compile(r"\[SOURCE:\s*([^\]]+)\]\s*(.+?)(?=\n\[SOURCE:|\Z)", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{3,}")


class GroundedFallbackLLM:
    """Deterministic extractive synthesizer grounded strictly in retrieved context and memory.

    Used automatically in hermetic tests and as a graceful fallback if Ollama times out.
    """

    def __init__(self, model_name: str = "grounded-extractive-fallback") -> None:
        self.model_name = model_name

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        del system_prompt, temperature
        query_match = re.search(r"USER QUERY:\s*(.+)", user_prompt)
        query = query_match.group(1).strip() if query_match else user_prompt[:200]
        q_terms = set(_TOKEN_RE.findall(query.lower()))

        sources = _CITATION_BLOCK_RE.findall(user_prompt)
        if sources:
            scored: list[tuple[int, str, str]] = []
            for label, body in sources:
                clean_body = " ".join(body.split())
                overlap = len(q_terms.intersection(_TOKEN_RE.findall(clean_body.lower())))
                scored.append((overlap, label.strip(), clean_body))
            scored.sort(key=lambda item: item[0], reverse=True)
            top = scored[:3]
            bullets = [f"- {body[:260]} [{label}]" for _score, label, body in top]
            text = "Com base nos documentos recuperados e no contexto registrado:\n" + "\n".join(bullets)
        else:
            mem_match = re.search(r"MEMORY CONTEXT:\s*(.+?)(?=\nUSER QUERY:|\Z)", user_prompt, re.DOTALL)
            mem_text = mem_match.group(1).strip() if mem_match else ""
            if mem_text and mem_text.lower() != "none":
                text = f"Com base na memória registrada da conversa e do perfil do usuário:\n{mem_text[:450]}"
            else:
                text = (
                    "Não encontrei evidências suficientes na base documental nem na memória "
                    f"para responder com segurança sobre: '{query}'."
                )

        return LLMResponse(
            text=text,
            model=self.model_name,
            provider="deterministic",
            prompt_tokens_est=max(1, len(user_prompt) // 4),
            completion_tokens_est=max(1, len(text) // 4),
            fallback_used=True,
        )


class OllamaLLMProvider:
    """Async Ollama chat provider with automatic fallback to GroundedFallbackLLM on errors."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b",
        timeout_seconds: float = 45.0,
        fallback: GroundedFallbackLLM | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._fallback = fallback or GroundedFallbackLLM()

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": 384},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = str(data.get("message", {}).get("content", "")).strip()
                if not text:
                    return await self._fallback.generate(system_prompt, user_prompt, temperature)
                return LLMResponse(
                    text=text,
                    model=self.model,
                    provider="ollama",
                    prompt_tokens_est=int(data.get("prompt_eval_count", len(user_prompt) // 4)),
                    completion_tokens_est=int(data.get("eval_count", len(text) // 4)),
                    fallback_used=False,
                )
        except Exception:
            return await self._fallback.generate(system_prompt, user_prompt, temperature)


class OpenAICompatLLMProvider:
    """OpenAI-compatible /chat/completions async provider with grounded fallback."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        fallback: GroundedFallbackLLM | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._fallback = fallback or GroundedFallbackLLM()

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = str(data["choices"][0]["message"]["content"]).strip()
                usage = data.get("usage", {})
                return LLMResponse(
                    text=text,
                    model=self.model,
                    provider="openai_compat",
                    prompt_tokens_est=int(usage.get("prompt_tokens", len(user_prompt) // 4)),
                    completion_tokens_est=int(usage.get("completion_tokens", len(text) // 4)),
                    fallback_used=False,
                )
        except Exception:
            return await self._fallback.generate(system_prompt, user_prompt, temperature)
