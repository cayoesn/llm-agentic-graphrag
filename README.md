<div align="center">

# 🧠🔍 `llm-agentic-graphrag` — Agentic Tri-Modal GraphRAG, Multi-Format OCR & Cognitive Memory Platform

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_%2B_SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenSearch](https://img.shields.io/badge/OpenSearch-2.18_Apache_2.0-005EB8?style=for-the-badge&logo=opensearch&logoColor=white)](https://opensearch.org/)
[![Neo4j](https://img.shields.io/badge/Neo4j-GraphRAG-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Workflow-1C3C3C?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![Tests](https://img.shields.io/badge/Tests-40_Passed_85%25_Cov-brightgreen?style=for-the-badge)](#automated-tests--quality-gates)
[![License](https://img.shields.io/badge/License-100%25_Open_Source-blue?style=for-the-badge)](LICENSE)

</div>

> **100% Open-Source Enterprise Reference Backend** unifying a **LangGraph Conversational Agent**, **3-Tier Cognitive Memory (Short-Term Redis + Long-Term PostgreSQL + Ebbinghaus Forgetting Curve + SIMD NumPy MMR)**, **Multi-Format ONNX OCR & Safe Recursive `.zip` Ingestion (7+ Extensions)**, **Tri-Modal Hybrid Retrieval (OpenSearch BM25 + HNSW kNN + Neo4j 2-Hop GraphRAG)**, **Resource-Level Observability (OpenTelemetry -> Arize Phoenix + Prometheus/Grafana)**, and an **Automated 4-Way RAG Evaluation & Ablation Suite**.

---

## 🌟 Core Engineering Capabilities

1. **Multi-Format Ingestion & ONNX OCR Pipeline (`app/ingestion/`)**
   - Supports **7+ file extensions** out of the box: **`.pdf`** (native text + automatic per-page **RapidOCR ONNX** fallback for scanned/image-only pages), **`.png/.jpg/.tiff`** (direct ONNX OCR), **`.docx`** (paragraphs + Markdown tables), **`.xlsx/.csv`** (structured sheets), **`.pptx`** (slides + tables + notes), **`.md/.txt/.html`**, and **recursive `.zip` archives** containing mixed documents & images.
   - **Security-Hardened `ZipSafetyGuard`**: in-memory bounded extraction protecting against **Zip Slip** (`../` and absolute paths), **Zip Bombs** (decompression ratio & total byte cap), **excessive nesting depth**, and corrupted archives.
   - **Layout-Aware Semantic Chunker** with full provenance (`archive_path`, `page_number`, `ocr_used`, `ocr_confidence`) and **SHA-256 deduplication**.

2. **Tri-Modal Hybrid Retrieval Engine (`app/rag/` + `app/graph/`)**
   - **OpenSearch 2.18 (Apache 2.0)** — Lucene core & Elasticsearch-compatible Query DSL with custom Portuguese/English analyzer (`brazilian` stemmer + `asciifolding`), **BM25 lexical search**, **HNSW dense kNN** (`FastEmbed ONNX intfloat/multilingual-e5-small`, 384d), and native Apache 2.0 **Hybrid Search Pipelines**.
   - **Neo4j Community GraphRAG** — Entity & relation extraction, modularity **Community Detection**, and **1–2 hop Cypher subgraph traversal** bridging facts across separate documents.
   - **Advanced RAG Pipeline**: Async **HyDE** (with timeout-safe deterministic fallback), **Weighted Tri-Modal RRF** fusing BM25 + kNN + GraphRAG in $\mathcal{O}(D + S + G + N \log K)$, **$\mathcal{O}(N \log K)$ Min-Heap Contextual Re-Ranker** (`heapq.nlargest`), and **$\mathcal{O}(S \log M)$ Chronological Context Compression**.

3. **Short-Term & Long-Term Cognitive Memory (`app/memory/`)**
   - **Short-Term Working Memory (Redis 7):** Per-`(user_id, session_id)` sliding conversation window + $\mathcal{O}(1)$ LRU cosine **Semantic Cache**.
   - **Long-Term 3-Tier Memory (PostgreSQL 16)** with strict `user_id` tenant isolation: Level-1 Episodic facts, Level-2 Consolidated Insights & persistent `UserProfile`, and Level-3 Global Behavioral Principles.
   - **Ebbinghaus Forgetting Curve** ($R = e^{-t / S_{\text{eff}}}$) with spaced-repetition reinforcement on recall and $\mathcal{O}(N)$ tri-tier consolidation (`ACTIVE` $\ge 0.50$, `CONSOLIDATING` $[0.20, 0.50)$, `ARCHIVED_COLD` $< 0.20$).
   - **SIMD NumPy Vectorized MMR** ($\mathcal{O}(K \cdot N)$) eliminating redundant memories before prompt injection.

4. **LangGraph Conversational Agent & Guardrails (`app/agent/` + `app/guardrails/`)**
   - Explicit 6-node **`StateGraph`**: `guardrail_input -> load_memory -> route_query -> retrieve_knowledge (parallel asyncio.gather) -> synthesize_answer -> persist_memory`.
   - Single-pass $\mathcal{O}(|T|)$ **LGPD/GDPR PII Vault** (reversible redaction/restoration) and **Direct + Indirect Prompt-Injection Guard** sanitizing both user queries and retrieved document chunks.
   - Guaranteed inline source citations (`[07_onboarding_bundle.zip::nested/badge_access.png#p.1]`) and inline **Atomic Claim Faithfulness** verification.

5. **Audit-Grade Resource Observability & Automated RAG Evaluation (`app/observability/` + `eval/`)**
   - **OpenTelemetry -> Arize Phoenix (`:6006`)**: Per-node and per-channel span trees proving every memory read/write, OCR page, BM25/kNN search, Neo4j traversal, and LLM call.
   - **Prometheus (`:9090`) + Auto-Provisioned Grafana Dashboard (`:3000`)**: Segregated counters, latency histograms, Ebbinghaus tier gauges, OCR metrics by extension, and live RAG evaluation gauges.
   - **Inline `telemetry_summary`**: Returned in every `/v1/chat` payload for instant auditability.
   - **4-Way Ablation RAG Eval Suite**: Built-in 7-format corpus generator + 10-case golden dataset benchmarking `bm25_only`, `vector_only`, `hybrid`, and `tri_modal` across `Hit@5`, `Recall@5`, `Precision@5`, `MRR`, `NDCG@5`, `Context Precision/Recall`, `Faithfulness`, and `Answer Relevancy`.

---

## 🧭 System Architecture

```mermaid
flowchart TD
    Client["Client (REST / SSE / CLI)"] --> API["FastAPI Gateway (:8000)"]
    API --> Guard["Guardrails O(|T|): PII Vault + Direct/Indirect Anti-Injection"]

    subgraph Ingestion["Multi-Format OCR & Safe ZIP Pipeline (7+ Extensions)"]
        API -- "POST /v1/ingest/upload" --> Pipeline["IngestionPipeline / Async Redis Worker"]
        Pipeline --> ZipGuard["ZipSafetyGuard (Zip-Slip, Zip-Bomb, Max-Depth)"]
        ZipGuard --> Extractors["PDF (Native + Scanned OCR), PNG/JPG/TIFF (RapidOCR ONNX), DOCX, XLSX/CSV, PPTX, MD/HTML"]
        Extractors --> Chunker["SemanticLayoutChunker + SHA-256 Deduplication"]
        Chunker --> Embedder["FastEmbed ONNX (multilingual-e5-small, 384d)"]
        Chunker --> GraphExt["Entity & Relation Extractor"]
    end

    subgraph Persistence["Open-Source Polyglot Persistence (~2.6 GiB RAM Total)"]
        Embedder --> OpenSearch["OpenSearch 2.18 (BM25 PT/EN + HNSW kNN + Hybrid Pipeline)"]
        GraphExt --> Neo4j["Neo4j 5.26 Community (Entities, Relations, Chunks, Communities)"]
        Redis["Redis 7 (Short-Term Window + O(1) Semantic Cache + Queue)"]
        Postgres["PostgreSQL 16 (3-Tier Long-Term Memory + User Profile)"]
    end

    subgraph Agent["LangGraph Conversational Agent"]
        Guard --> LoadMem["load_memory (Short-Term + Ebbinghaus/MMR Long-Term)"]
        LoadMem --> Router["route_query (memory_only | hybrid_rag | tri_modal_graphrag)"]
        Router --> Parallel["parallel_retrieve: HyDE + BM25 + kNN + Neo4j 2-Hop"]
        Parallel --> RRF["Tri-Modal RRF + Min-Heap Reranker O(N log K) + Compression"]
        RRF --> Synth["synthesize_answer (Ollama qwen2.5:1.5b + Citations + Faithfulness)"]
        Router -- "memory_only" --> Synth
        Synth --> Persist["persist_memory (Redis + Ebbinghaus Boost + Profile Update)"]
    end

    LoadMem <--> Redis
    LoadMem <--> Postgres
    Parallel <--> OpenSearch
    Parallel <--> Neo4j
    Persist --> Redis
    Persist --> Postgres

    subgraph Obs["Observability & Automated RAG Eval"]
        Agent -. "OTLP Spans" .-> Phoenix["Arize Phoenix UI (:6006)"]
        API -. "/metrics" .-> Prom["Prometheus (:9090)"] --> Grafana["Grafana Dashboard (:3000)"]
        EvalSuite["RAG Eval & 4-Way Ablation Suite"] -. "Gauges" .-> Prom
    end
```

---

## 📐 Key Mathematical Formulations & Big-O Complexity

- **Weighted Tri-Modal Reciprocal Rank Fusion (RRF):**
  $$\text{RRF}(d) = \sum_{m \in \{\text{BM25},\, \text{kNN},\, \text{Graph}\}} \frac{w_m}{k + \text{rank}_m(d)} \qquad (k = 60)$$
- **Ebbinghaus Forgetting Curve & Spaced Repetition:**
  $$R(\Delta t) = e^{-\frac{\Delta t}{S_{\text{eff}}}}, \qquad S_{\text{eff}} = \max\!\left(0.1,\; S \cdot (1 + \alpha \cdot c) \cdot \max(0.25, I)\right)$$
- **Vectorized Maximal Marginal Relevance (MMR):**
  $$\text{MMR} = \arg\max_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Score}(D_i, q) - (1-\lambda)\max_{D_j \in S} \cos(v_{D_i}, v_{D_j}) \right]$$

| Component | Complexity | Data Structure / Optimization |
| :--- | :---: | :--- |
| **PII Vault & Injection Guard** | $\mathcal{O}(\|T\|)$ | Single-pass pre-compiled unified regex |
| **Tri-Modal RRF Fusion** | $\mathcal{O}(D + S + G + N \log K)$ | Hash table + `heapq.nlargest` |
| **Contextual Re-Ranker** | $\mathcal{O}(N \log K)$ | Min-Heap (`heapq.nlargest`) |
| **Chronological Compression** | $\mathcal{O}(S \log M)$ | Heap top-$M$ + original index sort |
| **Ebbinghaus Consolidation** | $\mathcal{O}(N)$ | Single-pass tri-tier partitioning |
| **MMR Memory Diversification** | $\mathcal{O}(K \cdot N)$ | Normalized NumPy BLAS `matmul` + boolean mask |

---

## 📊 Verified Live Benchmark Results (CPU-Only Docker)

Executed via `make eval` against live **OpenSearch 2.18**, **Neo4j 5.26**, **PostgreSQL 16**, **Redis 7**, **FastEmbed ONNX**, **RapidOCR ONNX**, and **Ollama `qwen2.5:1.5b`** (total stack footprint: **~2.6 GiB RAM**):

| Retrieval Mode | Hit@5 | Recall@5 | MRR | NDCG@5 | Context Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bm25_only`** | 1.0000 | 1.0000 | 0.9333 | 0.9500 | 1.0000 |
| **`vector_only`** | 1.0000 | 1.0000 | 0.9333 | 0.9500 | 1.0000 |
| **`hybrid` (BM25 + kNN)** | 1.0000 | 1.0000 | 0.9333 | 0.9500 | 1.0000 |
| **`tri_modal` (+ Neo4j GraphRAG)** | **1.0000** | **1.0000** | **0.9333** | **0.9500** | **1.0000** |

- **End-to-End Agent (`qwen2.5:1.5b`):** Atomic Faithfulness **`1.0000`**, Answer Relevancy **`0.8523`**.
- **100% Recall@5** verified across `lexical_exact`, `ocr_scanned_pdf`, `ocr_image`, `structured_docx`, `tabular_xlsx`, `presentation_pptx`, `zip_nested_docs`, `zip_nested_ocr`, and `graph_multihop`.
- See full breakdown in [docs/RAG_EVALUATION.md](docs/RAG_EVALUATION.md) and generated [reports/rag_eval_report.md](reports/rag_eval_report.md).

---

## 🚀 Quickstart (Docker Compose — Runs Locally on CPU)

```bash
# 1. Start the full 10-container open-source stack (auto-pulls qwen2.5:1.5b in Ollama)
docker compose up -d --build

# 2. Verify all data stores are healthy
curl -s http://localhost:8000/health/ready | jq

# 3. Install local CLI/test environment (optional, for make demo / make eval / pytest)
make install

# 4. Run end-to-end demo (generates & ingests 7 formats + OCR + nested ZIP, multi-turn chat, memory & graph inspection)
make demo

# 5. Run the 4-way RAG Evaluation & Ablation Benchmark
make eval
```

### Live Endpoints & Observability UIs

| Service | URL | Purpose |
| :--- | :--- | :--- |
| **FastAPI Swagger UI** | `http://localhost:8000/docs` | Interactive REST & SSE API explorer |
| **Arize Phoenix Traces** | `http://localhost:6006` | OpenTelemetry span trees for every agent node, memory op, OCR & RAG query |
| **Grafana Dashboard** | `http://localhost:3000` | Pre-provisioned AI Engineering dashboard (anonymous admin enabled) |
| **Prometheus Metrics** | `http://localhost:9090` | Raw scrape targets & PromQL queries (`http://localhost:8000/metrics`) |
| **Neo4j Browser** | `http://localhost:7474` | Visual Knowledge Graph exploration (`neo4j` / `graphrag_secret`) |
| **OpenSearch REST** | `http://localhost:9200` | Direct BM25 / kNN / Hybrid Search Pipeline inspection |

### Example API Usage

```bash
# Upload any supported document (.pdf, .png, .jpg, .docx, .xlsx, .pptx, .md, .html, or .zip)
curl -X POST http://localhost:8000/v1/ingest/upload \
  -F "file=@data/demo_corpus/07_onboarding_bundle.zip"

# Chat with the agent (returns answer, citations, graph entities & full telemetry_summary)
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "cayo",
    "session_id": "sess-1",
    "query": "Who owns the project hosted on AlphaCloud Kubernetes infrastructure and which committee do they report to?"
  }'

# Inspect short-term & long-term cognitive memory + Ebbinghaus retention scores
curl http://localhost:8000/v1/memory/cayo?session_id=sess-1

# Trigger Ebbinghaus tri-tier consolidation
curl -X POST http://localhost:8000/v1/memory/cayo/consolidate

# Inspect Neo4j Knowledge Graph entities
curl http://localhost:8000/v1/graph/entities
```

---

## 🧪 Automated Tests & Quality Gates

All unit and end-to-end integration tests run **100% hermetically offline** (with real ONNX RapidOCR verification, Zip-Slip/Zip-Bomb security tests, Ebbinghaus boundary tests, multi-tenant isolation tests, indirect prompt-injection tests, and full 4-way RAG evaluation):

```bash
make test-cov   # 39 passed | 85% coverage across app/ & eval/
make lint       # ruff check (0 issues)
make typecheck  # mypy strict check across 53 source files (0 issues)
```

---

## 📚 Deep-Dive Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System topology, OpenSearch Apache 2.0 rationale, fault degradation, and Big-O matrix.
- [docs/MEMORY_DESIGN.md](docs/MEMORY_DESIGN.md) — Dual-layer short/long-term memory, Ebbinghaus equations, and vectorized MMR.
- [docs/RAG_EVALUATION.md](docs/RAG_EVALUATION.md) — 7-format corpus design, IR/RAGAS formulas, and live ablation results.
- [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) — OpenTelemetry span taxonomy, Prometheus metric catalog, and Grafana dashboard guide.
