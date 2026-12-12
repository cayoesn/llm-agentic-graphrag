# System Architecture — `llm-agentic-graphrag`

## 1. Architectural Vision

`llm-agentic-graphrag` unifies **Agentic Orchestration**, **Tri-Modal Hybrid Retrieval (OpenSearch BM25 + HNSW kNN + Neo4j GraphRAG)**, **Multi-Format ONNX OCR & Safe ZIP Ingestion**, **3-Tier Cognitive Memory (Ebbinghaus Decay + SIMD MMR)**, and **Resource-Level Observability (OpenTelemetry + Arize Phoenix + Prometheus/Grafana)** into a single 100% open-source, CPU-runnable reference backend.

---

## 2. End-to-End Topology

```mermaid
flowchart TD
    Client["Client (REST / SSE / CLI)"] --> API["FastAPI Gateway (app/api)"]
    API --> Guard["Single-Pass O(|T|) Guardrails: PII Vault + Prompt Injection"]

    subgraph Ingestion["Multi-Format OCR & Safe ZIP Pipeline (7+ Extensions)"]
        API -- "sync=true / Redis Queue" --> Worker["IngestionPipeline / Async Worker"]
        Worker --> ZipGuard["ZipSafetyGuard (Zip-Slip, Zip-Bomb, Max-Depth)"]
        ZipGuard --> Extractors["PDF (Native + Scanned OCR), PNG/JPG/TIFF (RapidOCR ONNX), DOCX, XLSX/CSV, PPTX, MD/HTML"]
        Extractors --> Chunker["SemanticLayoutChunker + SHA-256 Deduplication"]
        Chunker --> Embedder["FastEmbed ONNX (intfloat/multilingual-e5-small, 384d)"]
        Chunker --> GraphExt["Entity & Relation Extractor"]
    end

    subgraph Stores["Open-Source Polyglot Persistence"]
        Embedder --> OpenSearch["OpenSearch 2.x (Apache 2.0): BM25 PT/EN + Lucene HNSW kNN + Native Hybrid Pipeline"]
        GraphExt --> Neo4j["Neo4j Community: Document -> Chunk -> Entity -[RELATES_TO]-> Entity -> Community"]
        Redis["Redis 7: Short-Term Sliding Window + O(1) Semantic Cache + Queue"]
        Postgres["PostgreSQL 16: Long-Term 3-Tier Memory + User Profile"]
    end

    subgraph Agent["LangGraph StateGraph (6 Instrumented Nodes)"]
        Guard --> N1["1. guardrail_input"]
        N1 --> N2["2. load_memory"]
        N2 --> N3["3. route_query (memory_only | hybrid_rag | tri_modal_graphrag)"]
        N3 -- "memory_only" --> N5["5. synthesize_answer (Ollama qwen2.5:1.5b + Citations + Atomic Faithfulness)"]
        N3 -- "rag / graphrag" --> N4["4. retrieve_knowledge (Parallel HyDE + BM25 + kNN + Neo4j 2-Hop -> Tri-Modal RRF -> Min-Heap Rerank -> Compression)"]
        N4 --> N5
        N5 --> N6["6. persist_memory (Short-Term + Ebbinghaus Boost + Episodic/Profile Update)"]
    end

    N2 <--> Redis
    N2 <--> Postgres
    N4 <--> OpenSearch
    N4 <--> Neo4j
    N6 --> Redis
    N6 --> Postgres

    subgraph Observability["Full Resource-Level Observability & Evaluation"]
        Agent -. "OTLP Spans" .-> Phoenix["Arize Phoenix (:6006)"]
        API -. "/metrics" .-> Prom["Prometheus (:9090)"] --> Grafana["Grafana (:3000)"]
        Eval["4-Way Ablation Eval Suite"] -. "Gauges" .-> Prom
    end
```

---

## 3. Why OpenSearch (Apache 2.0) Instead of Proprietary Tiers?

- **Same Apache Lucene Core & Query DSL as Elasticsearch:** Full support for Portuguese (`brazilian` stemmer + `asciifolding`) and English lexical analyzers, exact keyword matching, fuzzy matching, and Lucene HNSW dense vectors (`cosinesimil`).
- **Zero Paywalled Features:** OpenSearch ships native `hybrid` Search Pipelines (`normalization-processor`) under Apache 2.0, while our application layer also implements **Weighted Tri-Modal RRF** to seamlessly blend **BM25 + Dense kNN + Neo4j GraphRAG** in $\mathcal{O}(D + S + G + N \log K)$ time.

---

## 4. Resilience & Graceful Degradation

Every downstream integration is isolated behind typed `Protocol` interfaces and fault boundaries:
- **HyDE Timeout:** `asyncio.wait_for(..., timeout=3.0)` falls back deterministically to multi-domain query expansion.
- **Neo4j Outage:** `TriModalRAGService` catches connection failures, records `degraded_components: ["graphrag"]` in `TurnTelemetry` and Prometheus, and serves Hybrid OpenSearch RAG without returning HTTP 500.
- **Ollama Timeout / Offline:** `OllamaLLMProvider` degrades cleanly to `GroundedFallbackLLM`, returning an extractive, citation-grounded response.
- **Indirect Prompt Injection:** Retrieved document chunks are scanned by `PromptInjectionGuard(source="document")` before prompt assembly so adversarial payloads inside uploaded PDFs/DOCX files cannot hijack the agent.

---

## 5. Algorithmic Complexity Matrix

| Subsystem | Operation | Complexity | Implementation |
| :--- | :--- | :--- | :--- |
| **Guardrails** | PII Redaction & Injection Scan | $\mathcal{O}(\|T\|)$ | Single-pass pre-compiled regex |
| **ZIP Guard** | Safe Recursive Unpacking | $\mathcal{O}(B)$ bounded by cap | In-memory bounded stream reader |
| **Tri-Modal RRF** | Fuse BM25 + kNN + GraphRAG | $\mathcal{O}(D + S + G + N \log K)$ | Hash table accumulation + `heapq.nlargest` |
| **Re-Ranker** | Top-$K$ Contextual Selection | $\mathcal{O}(N \log K)$ | Min-Heap (`heapq.nlargest`) |
| **Compression** | Relevant Sentence Extraction | $\mathcal{O}(S \log M)$ | Heap selection + chronological sort |
| **Memory Decay** | Tri-Tier Ebbinghaus Partition | $\mathcal{O}(N)$ | Single linear pass |
| **Memory Diversity** | Vectorized MMR Selection | $\mathcal{O}(K \cdot N)$ | NumPy BLAS `matmul` + boolean mask |
