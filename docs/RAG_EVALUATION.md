# RAG Evaluation Methodology & Live Ablation Benchmark

## 1. Curated Multi-Format Corpus (`eval/dataset_generator.py`)

To prove every link in the ingestion, OCR, hybrid search, and GraphRAG pipeline actually retrieves the right evidence, the built-in generator synthesizes a 7-extension corporate corpus (**Nexus Cloud Platform**):

| File | Extension | Extraction Path | Challenge Tested |
| :--- | :---: | :--- | :--- |
| `01_architecture_policy.pdf` | `.pdf` | Native text (`PyMuPDF`) | Exact error codes (`NX-4091`, `NX-4290`) & SLA numbers |
| `02_scanned_security_memo.pdf` | `.pdf` | **Image-only PDF -> RapidOCR ONNX** | Scanned PDF OCR detection & indexing (`SEC-7721`) |
| `03_incident_diagram.png` | `.png` | **RapidOCR ONNX** | Standalone image OCR (`INC-501`, `SRE OnCall`, `48 hours`) |
| `04_vendor_contracts.docx` | `.docx` | `python-docx` paragraphs + tables | Structured vendor table + 1st hop (`AlphaCloud -> Project Helios`) |
| `05_finops_budget.xlsx` | `.xlsx` | `openpyxl` multi-column sheet | Tabular financial records (`4200 USD`, `11800 USD`) |
| `06_q4_roadmap.pptx` | `.pptx` | `python-pptx` slides | 2nd hop GraphRAG (`Marina Silva -> Project Helios -> Security Committee`) |
| `07_onboarding_bundle.zip` | `.zip` | **ZipSafetyGuard + recursive extract + nested OCR** | Nested `.md`, `.docx`, AND **`.png` OCR inside a ZIP** (`ZT-304`, `FIDO2`) |

---

## 2. Evaluation Metrics (`eval/metrics.py`)

- **Information Retrieval (IR):**
  - **Hit Rate@K**, **Recall@K**, **Precision@K**
  - **MRR (Mean Reciprocal Rank):** $\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$
  - **NDCG@K:** Normalized Discounted Cumulative Gain with binary relevance over unique expected source documents
- **RAGAS-Style Generation & Context Quality:**
  - **Context Precision** & **Context Recall**
  - **Atomic Faithfulness:** Sentence-level claim decomposition verified against retrieved chunks + memory context
  - **Citation Accuracy** & **Answer Relevancy**

---

## 3. Verified Live Docker Results (`OpenSearch 2.18` + `Neo4j 5.26` + `FastEmbed ONNX` + `Ollama qwen2.5:1.5b`)

Executed via `make eval` (`python -m eval.runner --base-url http://localhost:8000 --output-dir reports`) on CPU-only Docker:

### 4-Way Retrieval Ablation

| Mode | Hit@5 | Recall@5 | Precision@5 | MRR | NDCG@5 | Context Precision | Context Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bm25_only`** | 1.0000 | 1.0000 | 0.2650 | 0.9333 | 0.9500 | 1.0000 | 1.0000 |
| **`vector_only`** | 1.0000 | 1.0000 | 0.2400 | 0.9333 | 0.9500 | 0.9950 | 1.0000 |
| **`hybrid`** | 1.0000 | 1.0000 | 0.2600 | 0.9333 | 0.9500 | 1.0000 | 1.0000 |
| **`tri_modal`** | **1.0000** | **1.0000** | 0.2400 | **0.9333** | **0.9500** | 0.9450 | **1.0000** |

### End-to-End Agent Quality (`qwen2.5:1.5b` local CPU)

| Metric | Live Score |
| :--- | :---: |
| **Atomic Faithfulness** | **1.0000** |
| **Answer Relevancy** | **0.8523** |
| **Recall@5 on `ocr_scanned_pdf`** | **1.0000** |
| **Recall@5 on `ocr_image`** | **1.0000** |
| **Recall@5 on `zip_nested_ocr`** | **1.0000** |
| **Recall@5 on `graph_multihop` (2-hop Neo4j)** | **1.0000** |

Full raw JSON and Markdown reports are automatically saved to `reports/rag_eval_report.json` and `reports/rag_eval_report.md`, and exported as Prometheus gauges under `rag_eval_metric_gauge`.
