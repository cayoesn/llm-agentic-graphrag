"""Unit tests for deterministic embeddings, Ollama fallback, and GroundedFallbackLLM."""

import numpy as np

from app.providers.embeddings import DeterministicHashEmbedder
from app.providers.llm import GroundedFallbackLLM, OllamaLLMProvider


async def test_deterministic_embedder_similarity() -> None:
    embedder = DeterministicHashEmbedder(dimension=384)
    v_query = np.array(await embedder.embed_query("Nexus failover error code NX-4091"))
    v_match, v_other = [
        np.array(v)
        for v in await embedder.embed_documents(
            [
                "Error code NX-4091 triggers Nexus failover in 15 seconds.",
                "Quarterly cafeteria menu includes salad and pasta.",
            ]
        )
    ]
    assert v_query.shape == (384,)
    assert float(np.dot(v_query, v_match)) > float(np.dot(v_query, v_other))


async def test_grounded_fallback_llm_preserves_citations() -> None:
    llm = GroundedFallbackLLM()
    prompt = (
        "[SOURCE: policy.pdf#p.1] Error code NX-4091 requires failover within 15 seconds.\n"
        "[SOURCE: budget.xlsx#p.1] Cafeteria budget is 500 USD.\n"
        "USER QUERY: What does NX-4091 require?"
    )
    resp = await llm.generate("You are a grounded assistant.", prompt)
    assert resp.fallback_used is True
    assert "[policy.pdf#p.1]" in resp.text
    assert "NX-4091" in resp.text


async def test_ollama_provider_degrades_gracefully_when_unreachable() -> None:
    provider = OllamaLLMProvider(base_url="http://127.0.0.1:19999", timeout_seconds=0.3)
    resp = await provider.generate(
        "System",
        "[SOURCE: guide.md#p.1] Always rotate tokens every 30 days.\nUSER QUERY: How often rotate tokens?",
    )
    assert resp.fallback_used is True
    assert "[guide.md#p.1]" in resp.text
