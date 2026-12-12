"""Additional unit tests covering chunker long-paragraph splitting, semantic cache LRU, CSV extraction, and worker loop."""

import asyncio
import base64
import json
from typing import Any

from app.ingestion.chunker import SemanticLayoutChunker
from app.ingestion.extractors import DocumentExtractorRegistry
from app.ingestion.models import ExtractedDocument, ExtractedPage, IngestionReport
from app.ingestion.ocr import RapidOCREngine
from app.ingestion.worker import run_worker_loop
from app.memory.short_term import InMemoryShortTermMemoryStore


def test_chunker_long_paragraphs_and_overlap() -> None:
    long_text = (
        "Sentence one explains Nexus Cloud failover rules. "
        "Sentence two details OpenSearch HNSW quantization parameters. "
        "Sentence three explains Neo4j GraphRAG two-hop traversal.\n\n"
        + ("A" * 160)
    )
    doc = ExtractedDocument(
        doc_id="doc-long",
        filename="long.md",
        extension=".md",
        sha256="abc",
        pages=[ExtractedPage(page_number=1, text=long_text)],
    )
    chunker = SemanticLayoutChunker(chunk_size=100, chunk_overlap=20)
    chunks, _dedup = chunker.chunk(doc)
    assert len(chunks) >= 3
    assert all(len(c.content) <= 120 for c in chunks)


def test_csv_extractor() -> None:
    reg = DocumentExtractorRegistry(ocr_engine=RapidOCREngine())
    docs = reg.extract("teams.csv", b"Team,BudgetUSD\nPlatform,4200\nSecurity,2900\n")
    assert len(docs) == 1
    assert "Platform" in docs[0].pages[0].text
    assert "4200" in docs[0].pages[0].text


async def test_short_term_semantic_cache_hit_miss_and_lru_eviction() -> None:
    store = InMemoryShortTermMemoryStore(cache_capacity=2)
    await store.store_semantic_cache("u1", [1.0, 0.0, 0.0], "answer-1")
    await store.store_semantic_cache("u1", [0.0, 1.0, 0.0], "answer-2")
    # Hit first entry -> promotes it in LRU
    hit = await store.lookup_semantic_cache("u1", [0.99, 0.01, 0.0], threshold=0.90)
    assert hit == "answer-1"
    # Insert third -> evicts answer-2 (least recently used)
    await store.store_semantic_cache("u1", [0.0, 0.0, 1.0], "answer-3")
    assert await store.lookup_semantic_cache("u1", [0.0, 1.0, 0.0], threshold=0.90) is None
    assert await store.lookup_semantic_cache("u1", [1.0, 0.0, 0.0], threshold=0.90) == "answer-1"
    # Strict user isolation on semantic cache
    assert await store.lookup_semantic_cache("u2", [1.0, 0.0, 0.0], threshold=0.90) is None


async def test_async_worker_loop_processes_queued_job() -> None:
    payload = json.dumps(
        {
            "job_id": "job-w1",
            "filename": "note.txt",
            "content_b64": base64.b64encode(b"hello worker").decode("ascii"),
        }
    )

    class FakeRedis:
        def __init__(self) -> None:
            self.items = [("ingestion:jobs", payload)]
            self.kv: dict[str, str] = {}

        async def blpop(self, keys: list[str], timeout: int = 2) -> Any:
            del keys, timeout
            if self.items:
                return self.items.pop(0)
            stop.set()
            return None

        async def set(self, key: str, value: str, ex: int = 0) -> None:
            del ex
            self.kv[key] = value

    class FakePipeline:
        async def process_bytes(self, filename: str, content: bytes, job_id: str) -> IngestionReport:
            assert filename == "note.txt"
            assert content == b"hello worker"
            return IngestionReport(job_id=job_id, status="completed", files_processed=1, chunks_created=1)

    stop = asyncio.Event()
    fake_redis = FakeRedis()
    await run_worker_loop(fake_redis, "ingestion:jobs", FakePipeline(), stop_event=stop)  # type: ignore[arg-type]
    stored = json.loads(fake_redis.kv["ingestion:status:job-w1"])
    assert stored["status"] == "completed"
    assert stored["report"]["chunks_created"] == 1


async def test_question_does_not_overwrite_user_profile_and_openai_fallback() -> None:
    from app.memory.service import CognitiveMemoryService
    from app.providers.llm import OpenAICompatLLMProvider

    facts, updates = CognitiveMemoryService._extract_user_facts(
        "Você lembra meu nome e como prefiro receber respostas?"
    )
    assert facts == []
    assert updates == {}

    facts2, updates2 = CognitiveMemoryService._extract_user_facts(
        "Meu nome é Cayo Eduardo, trabalho como Staff AI Engineer e eu prefiro respostas objetivas."
    )
    assert updates2["name"] == "Cayo Eduardo"
    assert updates2["role"] == "Staff AI Engineer"
    assert len(facts2) == 3

    compat = OpenAICompatLLMProvider(
        base_url="http://127.0.0.1:19999",
        api_key="test-key",
        model="gpt-4o-mini",
        timeout_seconds=0.2,
    )
    resp = await compat.generate("Sys", "[SOURCE: a.md#p.1] Nexus SLA is 99.99%.\nUSER QUERY: SLA?")
    assert resp.fallback_used is True
    assert "[a.md#p.1]" in resp.text

