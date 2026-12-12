# Observability Guide — OpenTelemetry, Arize Phoenix, Prometheus & Grafana

Every resource invoked by the agent and ingestion pipeline is explicitly instrumented so you can **prove and measure** when Short-Term Memory, Long-Term Memory, Ebbinghaus Reinforcement, HyDE, OpenSearch BM25, OpenSearch HNSW kNN, Neo4j GraphRAG, Reranker, OCR, and ZIP unpacking are utilized.

---

## 1. Three Correlated Telemetry Pillars

1. **Distributed Tracing (OpenTelemetry -> Arize Phoenix at `http://localhost:6006`)**
   - Every LangGraph node and retrieval channel emits a child span under the turn's root `trace_id`:
     - `agent.node.guardrail_input`
     - `agent.node.load_memory`
     - `agent.node.route_query`
     - `agent.node.retrieve_knowledge`
       - `agent.rag.hyde`
       - `agent.rag.opensearch.bm25`
       - `agent.rag.opensearch.knn`
       - `agent.rag.graphrag.traverse`
       - `agent.rag.rerank_and_compress`
     - `agent.node.synthesize_answer`
     - `agent.node.persist_memory`
   - Ingestion & OCR emit: `ingestion.pipeline.process`, `ingestion.zip.unpack`, `ingestion.extract`, `ingestion.ocr.pdf_page`, `ingestion.ocr.image`, `ingestion.embed_and_index`, `ingestion.graphrag.index`.

2. **Prometheus Metrics (`GET /metrics` -> Prometheus `:9090` -> Grafana `:3000`)**
   - `agent_resource_activations_total{resource, outcome}` — Exact count of activations for `short_term_memory`, `long_term_memory`, `hyde`, `opensearch_bm25`, `opensearch_knn`, `graphrag`, `reranker`, `llm_generate`, `guardrail_pii`, `guardrail_injection`.
   - `agent_stage_latency_seconds{stage}` — P50/P95/P99 latency histograms per LangGraph node and search channel.
   - `memory_operations_total{layer, operation}` & `memory_tier_items{tier}` — Short/long-term reads, writes, spaced-repetition reinforcements, and Ebbinghaus tier counts.
   - `ingestion_files_total{extension, ocr_used, status}`, `ingestion_chunks_total{store}`, `ocr_confidence_score`.
   - `rag_eval_metric_gauge{suite, mode, metric}` — Live RAG quality gauges (`hit_rate_at_5`, `recall_at_5`, `mrr`, `ndcg_at_5`, `context_precision`, `context_recall`, `faithfulness`, `citation_accuracy`, `answer_relevancy`).

3. **Inline API Transparency (`telemetry_summary`)**
   - Every `POST /v1/chat` response returns a structured `telemetry_summary` JSON object containing `trace_id`, `route_decision`, `resources_activated`, per-channel hit counts, Ebbinghaus reinforcement counts, `faithfulness_score`, `degraded_components`, and `stage_latencies_ms`.
