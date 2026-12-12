"""OpenSearch 2.x Apache 2.0 Hybrid Search client (BM25 + HNSW kNN + native Search Pipeline) & InMemory fake."""

import contextlib
import math
import re
from collections import Counter
from typing import Any, Protocol

import numpy as np
from opensearchpy import AsyncOpenSearch

from app.ingestion.models import DocumentChunk
from app.rag.models import SearchHit

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{2,}")


def build_index_mapping(embedding_dim: int = 384) -> dict[str, Any]:
    """Build OpenSearch 2.x index mapping with Portuguese/English analyzer and Lucene HNSW kNN vector."""
    return {
        "settings": {
            "index": {
                "knn": True,
                "number_of_shards": 1,
                "number_of_replicas": 0,
            },
            "analysis": {
                "filter": {
                    "brazilian_stemmer": {
                        "type": "stemmer",
                        "language": "brazilian",
                    }
                },
                "analyzer": {
                    "multilingual_folded": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding", "brazilian_stemmer"],
                    }
                },
            },
        },
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "source_file": {"type": "keyword"},
                "archive_path": {"type": "keyword"},
                "extension": {"type": "keyword"},
                "page_number": {"type": "integer"},
                "chunk_index": {"type": "integer"},
                "ocr_used": {"type": "boolean"},
                "ocr_confidence": {"type": "float"},
                "sha256": {"type": "keyword"},
                "content": {
                    "type": "text",
                    "analyzer": "multilingual_folded",
                    "fields": {"exact": {"type": "text", "analyzer": "standard"}},
                },
                "embedding": {
                    "type": "knn_vector",
                    "dimension": embedding_dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene",
                        "parameters": {"ef_construction": 128, "m": 16},
                    },
                },
                "metadata": {"type": "object", "enabled": True},
            }
        },
    }


def build_hybrid_pipeline_body(bm25_weight: float = 0.45, knn_weight: float = 0.55) -> dict[str, Any]:
    """Build native OpenSearch Apache 2.0 hybrid search normalization pipeline."""
    total = max(1e-6, bm25_weight + knn_weight)
    return {
        "description": "Hybrid BM25 + HNSW kNN score normalization pipeline (Apache 2.0)",
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": {
                            "weights": [
                                round(bm25_weight / total, 4),
                                round(knn_weight / total, 4),
                            ]
                        },
                    },
                }
            }
        ],
    }


class HybridSearchStore(Protocol):
    """Protocol shared by OpenSearchHybridStore and InMemoryHybridStore."""

    async def ensure_index(self) -> None:
        ...

    async def index_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        ...

    async def search_bm25(self, query: str, top_k: int = 10) -> list[SearchHit]:
        ...

    async def search_knn(self, query_vector: list[float], top_k: int = 10) -> list[SearchHit]:
        ...

    async def search_hybrid_native(self, query: str, query_vector: list[float], top_k: int = 10) -> list[SearchHit]:
        ...

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]:
        ...

    async def count_documents(self) -> int:
        ...

    async def health_check(self) -> bool:
        ...

    async def close(self) -> None:
        ...


class OpenSearchHybridStore:
    """Production AsyncOpenSearch client supporting BM25, HNSW kNN, and native Hybrid Search Pipelines."""

    def __init__(
        self,
        url: str = "http://localhost:9200",
        index_name: str = "knowledge_chunks",
        pipeline_name: str = "hybrid_rrf_pipeline",
        embedding_dim: int = 384,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.url = url
        self.index_name = index_name
        self.pipeline_name = pipeline_name
        self.embedding_dim = embedding_dim
        self.client = AsyncOpenSearch(
            hosts=[url],
            timeout=timeout_seconds,
            use_ssl=url.startswith("https"),
            verify_certs=False,
        )

    async def ensure_index(self) -> None:
        exists = await self.client.indices.exists(index=self.index_name)
        if not exists:
            await self.client.indices.create(
                index=self.index_name,
                body=build_index_mapping(self.embedding_dim),
            )
        with contextlib.suppress(Exception):
            await self.client.transport.perform_request(
                "PUT",
                f"/_search/pipeline/{self.pipeline_name}",
                body=build_hybrid_pipeline_body(),
            )

    async def index_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        await self.ensure_index()
        bulk_lines: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            bulk_lines.append({"index": {"_index": self.index_name, "_id": chunk.chunk_id}})
            bulk_lines.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source_file": chunk.source_file,
                    "archive_path": chunk.archive_path,
                    "extension": chunk.extension,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "ocr_used": chunk.ocr_used,
                    "ocr_confidence": chunk.ocr_confidence,
                    "sha256": chunk.sha256,
                    "embedding": vector,
                    "metadata": chunk.metadata,
                }
            )
        await self.client.bulk(body=bulk_lines, refresh="wait_for")
        return len(chunks)

    async def search_bm25(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if not query.strip():
            return []
        body = {
            "size": top_k,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["content^2", "content.exact^3", "source_file"],
                    "type": "best_fields",
                    "fuzziness": "AUTO",
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp, channel="bm25")

    async def search_knn(self, query_vector: list[float], top_k: int = 10) -> list[SearchHit]:
        if not query_vector:
            return []
        body = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_vector,
                        "k": top_k,
                    }
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp, channel="knn")

    async def search_hybrid_native(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = 10,
    ) -> list[SearchHit]:
        body = {
            "size": top_k,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["content^2", "content.exact^3"],
                            }
                        },
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_vector,
                                    "k": top_k,
                                }
                            }
                        },
                    ]
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await self.client.search(
            index=self.index_name,
            body=body,
            params={"search_pipeline": self.pipeline_name},
        )
        return self._parse_hits(resp, channel="hybrid_native")

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]:
        if not chunk_ids:
            return []
        resp = await self.client.mget(
            index=self.index_name,
            body={"ids": chunk_ids},
            params={"_source_excludes": "embedding"},
        )
        hits: list[SearchHit] = []
        for rank, doc in enumerate(resp.get("docs", []), start=1):
            if doc.get("found"):
                src = doc["_source"]
                hits.append(
                    SearchHit(
                        chunk_id=src["chunk_id"],
                        doc_id=src["doc_id"],
                        source_file=src["source_file"],
                        archive_path=src.get("archive_path"),
                        extension=src.get("extension", ".txt"),
                        page_number=int(src.get("page_number", 1)),
                        content=src["content"],
                        score=round(1.0 / rank, 4),
                        channel="graph",
                        ocr_used=bool(src.get("ocr_used", False)),
                        metadata=src.get("metadata", {}),
                    )
                )
        return hits

    async def count_documents(self) -> int:
        exists = await self.client.indices.exists(index=self.index_name)
        if not exists:
            return 0
        resp = await self.client.count(index=self.index_name)
        return int(resp.get("count", 0))

    async def health_check(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self.client.close()

    @staticmethod
    def _parse_hits(resp: dict[str, Any], channel: Any) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for item in resp.get("hits", {}).get("hits", []):
            src = item.get("_source", {})
            hits.append(
                SearchHit(
                    chunk_id=src.get("chunk_id", item.get("_id", "")),
                    doc_id=src.get("doc_id", ""),
                    source_file=src.get("source_file", "unknown"),
                    archive_path=src.get("archive_path"),
                    extension=src.get("extension", ".txt"),
                    page_number=int(src.get("page_number", 1)),
                    content=src.get("content", ""),
                    score=float(item.get("_score") or 0.0),
                    channel=channel,
                    ocr_used=bool(src.get("ocr_used", False)),
                    metadata=src.get("metadata", {}),
                )
            )
        return hits


class InMemoryHybridStore:
    """Faithful in-memory Okapi BM25 + SIMD NumPy Cosine kNN store for hermetic tests."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._tokens: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}

    async def ensure_index(self) -> None:
        return None

    async def index_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            arr = np.array(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._vectors[chunk.chunk_id] = arr / norm if norm > 0 else arr
            toks = _TOKEN_RE.findall(chunk.content.lower())
            self._tokens[chunk.chunk_id] = Counter(toks)
            self._doc_lengths[chunk.chunk_id] = len(toks)
        return len(chunks)

    async def search_bm25(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if not self._chunks or not query.strip():
            return []
        q_tokens = _TOKEN_RE.findall(query.lower())
        if not q_tokens:
            return []

        n_docs = len(self._chunks)
        avgdl = sum(self._doc_lengths.values()) / max(1, n_docs)

        df: dict[str, int] = {}
        for tok in set(q_tokens):
            df[tok] = sum(1 for counts in self._tokens.values() if counts[tok] > 0)

        scored: list[tuple[float, DocumentChunk]] = []
        for cid, chunk in self._chunks.items():
            counts = self._tokens[cid]
            dl = self._doc_lengths[cid]
            score = 0.0
            for tok in q_tokens:
                tf = counts[tok]
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avgdl)))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchHit(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                source_file=c.source_file,
                archive_path=c.archive_path,
                extension=c.extension,
                page_number=c.page_number,
                content=c.content,
                score=round(s, 6),
                channel="bm25",
                ocr_used=c.ocr_used,
                metadata=c.metadata,
            )
            for s, c in scored[:top_k]
        ]

    async def search_knn(self, query_vector: list[float], top_k: int = 10) -> list[SearchHit]:
        if not self._chunks or not query_vector:
            return []
        q_arr = np.array(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        q_arr = q_arr / q_norm

        ids = list(self._chunks.keys())
        mat = np.stack([self._vectors[cid] for cid in ids], axis=0)
        sims = np.matmul(mat, q_arr)
        order = np.argsort(-sims)[:top_k]

        results: list[SearchHit] = []
        for idx in order:
            sim_val = float(sims[int(idx)])
            if sim_val <= 0.0:
                continue
            c = self._chunks[ids[int(idx)]]
            results.append(
                SearchHit(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    source_file=c.source_file,
                    archive_path=c.archive_path,
                    extension=c.extension,
                    page_number=c.page_number,
                    content=c.content,
                    score=round(sim_val, 6),
                    channel="knn",
                    ocr_used=c.ocr_used,
                    metadata=c.metadata,
                )
            )
        return results

    async def search_hybrid_native(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = 10,
    ) -> list[SearchHit]:
        bm25 = await self.search_bm25(query, top_k=top_k)
        knn = await self.search_knn(query_vector, top_k=top_k)
        scores: dict[str, float] = {}
        store: dict[str, SearchHit] = {}
        for rank, hit in enumerate(bm25, start=1):
            store[hit.chunk_id] = hit
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (60 + rank)
        for rank, hit in enumerate(knn, start=1):
            store.setdefault(hit.chunk_id, hit)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (60 + rank)
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            store[cid].model_copy(update={"score": round(sc, 6), "channel": "hybrid_native"})
            for cid, sc in ordered
        ]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for rank, cid in enumerate(chunk_ids, start=1):
            c = self._chunks.get(cid)
            if c:
                hits.append(
                    SearchHit(
                        chunk_id=c.chunk_id,
                        doc_id=c.doc_id,
                        source_file=c.source_file,
                        archive_path=c.archive_path,
                        extension=c.extension,
                        page_number=c.page_number,
                        content=c.content,
                        score=round(1.0 / rank, 4),
                        channel="graph",
                        ocr_used=c.ocr_used,
                        metadata=c.metadata,
                    )
                )
        return hits

    async def count_documents(self) -> int:
        return len(self._chunks)

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        return None
