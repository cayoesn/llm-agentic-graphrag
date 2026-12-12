# RAG Evaluation & 4-Way Ablation Report (`nexus_7format_golden`)

- **Generated At:** `2026-12-12T14:19:40.537920+00:00`
- **Golden Cases Evaluated:** `10` (7 extensions + OCR + nested ZIP + 2-hop GraphRAG)

## 1. Retrieval Ablation Benchmark (BM25 vs Vector vs Hybrid vs Tri-Modal GraphRAG)

| Mode | Hit@5 | Recall@5 | Precision@5 | MRR | NDCG@5 | Context Precision | Context Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **bm25_only** | 1.0000 | 1.0000 | 0.2650 | 0.9333 | 0.9500 | 1.0000 | 1.0000 |
| **vector_only** | 1.0000 | 1.0000 | 0.2400 | 0.9333 | 0.9500 | 0.9950 | 1.0000 |
| **hybrid** | 1.0000 | 1.0000 | 0.2600 | 0.9333 | 0.9500 | 1.0000 | 1.0000 |
| **tri_modal** | 1.0000 | 1.0000 | 0.2400 | 0.9333 | 0.9500 | 0.9450 | 1.0000 |

## 2. End-to-End Agent Quality (RAGAS-Style)

| Metric | Score |
| :--- | :---: |
| **Atomic Faithfulness** | `1.0000` |
| **Citation Accuracy** | `0.2400` |
| **Answer Relevancy** | `0.8523` |

## 3. Recall@5 by Challenge Category (Tri-Modal)

| Category | Recall@5 |
| :--- | :---: |
| `graph_multihop` | `1.0000` |
| `lexical_exact` | `1.0000` |
| `ocr_image` | `1.0000` |
| `ocr_scanned_pdf` | `1.0000` |
| `presentation_pptx` | `1.0000` |
| `structured_docx` | `1.0000` |
| `tabular_xlsx` | `1.0000` |
| `zip_nested_docs` | `1.0000` |
| `zip_nested_ocr` | `1.0000` |

## 4. Per-Case Verification Matrix

| Case | Category | Recall@5 | Faithfulness | Answer Relevancy | Top Cited Sources |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `q01_lexical_code` | `lexical_exact` | 1.00 | 1.00 | 0.91 | `01_architecture_policy.pdf, 07_onboarding_bundle.zip::nested/badge_access.png, 03_incident_diagram.png` |
| `q02_rate_limit` | `lexical_exact` | 1.00 | 1.00 | 0.98 | `01_architecture_policy.pdf, 05_finops_budget.xlsx, 03_incident_diagram.png` |
| `q03_ocr_scanned_pdf` | `ocr_scanned_pdf` | 1.00 | 1.00 | 0.70 | `02_scanned_security_memo.pdf, 01_architecture_policy.pdf, 06_q4_roadmap.pptx` |
| `q04_ocr_image_png` | `ocr_image` | 1.00 | 1.00 | 0.94 | `03_incident_diagram.png, 01_architecture_policy.pdf, 04_vendor_contracts.docx` |
| `q05_docx_vendor` | `structured_docx` | 1.00 | 1.00 | 0.94 | `04_vendor_contracts.docx, 01_architecture_policy.pdf, 02_scanned_security_memo.pdf` |
| `q06_xlsx_finops` | `tabular_xlsx` | 1.00 | 1.00 | 0.48 | `04_vendor_contracts.docx, 06_q4_roadmap.pptx, 05_finops_budget.xlsx` |
| `q07_pptx_roadmap` | `presentation_pptx` | 1.00 | 1.00 | 0.98 | `06_q4_roadmap.pptx, 06_q4_roadmap.pptx, 07_onboarding_bundle.zip::nested/api_guidelines.md` |
| `q08_zip_nested_md` | `zip_nested_docs` | 1.00 | 1.00 | 0.90 | `07_onboarding_bundle.zip::nested/api_guidelines.md, 01_architecture_policy.pdf, 01_architecture_policy.pdf` |
| `q09_zip_nested_ocr` | `zip_nested_ocr` | 1.00 | 1.00 | 0.96 | `07_onboarding_bundle.zip::nested/badge_access.png, 01_architecture_policy.pdf, 01_architecture_policy.pdf` |
| `q10_graph_multihop` | `graph_multihop` | 1.00 | 1.00 | 0.73 | `04_vendor_contracts.docx, 06_q4_roadmap.pptx, 01_architecture_policy.pdf` |
