"""CPU-optimized ONNX embedding provider (FastEmbed) and deterministic test embedder."""

import asyncio
import hashlib
import math
import re
from typing import Any

import numpy as np

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{2,}")


class DeterministicHashEmbedder:
    """Zero-dependency deterministic dense embedder using signed feature hashing + n-grams.

    Produces L2-normalized semantic-friendly vectors for fast hermetic tests and offline fallback.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return [0.0] * self.dimension

        features: list[str] = list(tokens)
        # Add character trigrams for morphological robustness (PT-BR / EN)
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"#{tok[i : i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 if not feat.startswith("#") else 0.35
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return [round(float(x), 6) for x in vec.tolist()]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class FastEmbedProvider:
    """Local CPU ONNX Runtime embedding engine via FastEmbed (intfloat/multilingual-e5-small)."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        dimension: int = 384,
        fallback: DeterministicHashEmbedder | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model: Any | None = None
        self._fallback = fallback or DeterministicHashEmbedder(dimension=dimension)

    def _load_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _embed_sync(self, texts: list[str], prefix: str) -> list[list[float]]:
        model = self._load_model()
        prefixed = [f"{prefix}{t}" if "e5" in self.model_name.lower() else t for t in texts]
        vectors = [vec.tolist() for vec in model.embed(prefixed)]
        normalized: list[list[float]] = []
        for vec in vectors:
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            normalized.append([float(v / norm) for v in vec])
        return normalized

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return await asyncio.to_thread(self._embed_sync, texts, "passage: ")
        except Exception:
            return await self._fallback.embed_documents(texts)

    async def embed_query(self, query: str) -> list[float]:
        try:
            vectors = await asyncio.to_thread(self._embed_sync, [query], "query: ")
            return vectors[0]
        except Exception:
            return await self._fallback.embed_query(query)
