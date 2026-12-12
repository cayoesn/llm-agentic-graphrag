"""Automated RAG Evaluation & 4-Way Ablation Benchmark Runner (BM25 vs Vector vs Hybrid vs Tri-Modal GraphRAG)."""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.agent.graph import AgenticGraphRAGWorkflow
from app.observability.metrics import MetricsRegistry, metrics_registry
from app.rag.models import RetrievalMode
from app.rag.service import TriModalRAGService
from eval.metrics import (
    answer_relevancy,
    citation_accuracy,
    context_precision,
    context_recall,
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
ABLATION_MODES: tuple[RetrievalMode, ...] = ("bm25_only", "vector_only", "hybrid", "tri_modal")


class EvalCase(BaseModel):
    id: str
    category: str
    query: str
    expected_sources: list[str]
    expected_keywords: list[str]


class ModeAggregateMetrics(BaseModel):
    mode: RetrievalMode
    cases_evaluated: int
    hit_rate_at_5: float
    recall_at_5: float
    precision_at_5: float
    mrr: float
    ndcg_at_5: float
    context_precision: float
    context_recall: float


class EndToEndAgentMetrics(BaseModel):
    cases_evaluated: int
    avg_faithfulness: float
    avg_citation_accuracy: float
    avg_answer_relevancy: float
    per_category_recall_at_5: dict[str, float] = Field(default_factory=dict)


class RAGEvalReport(BaseModel):
    suite_name: str = "nexus_7format_golden"
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    ablation: list[ModeAggregateMetrics] = Field(default_factory=list)
    agent_e2e: EndToEndAgentMetrics
    case_details: list[dict[str, Any]] = Field(default_factory=list)


def load_golden_dataset(path: Path = GOLDEN_DATASET_PATH) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


class RAGEvaluationRunner:
    """Runs 4-way retrieval ablation + end-to-end agent evaluation and exports Prometheus gauges."""

    def __init__(
        self,
        rag_service: TriModalRAGService,
        agent: AgenticGraphRAGWorkflow,
        registry: MetricsRegistry | None = None,
    ) -> None:
        self.rag_service = rag_service
        self.agent = agent
        self._registry = registry or metrics_registry

    async def run(
        self,
        cases: list[EvalCase] | None = None,
        top_k: int = 5,
    ) -> RAGEvalReport:
        dataset = cases or load_golden_dataset()
        ablation_results: list[ModeAggregateMetrics] = []
        tri_modal_category_recalls: dict[str, list[float]] = {}

        for mode in ABLATION_MODES:
            hits, recalls, precs, mrrs, ndcgs, c_precs, c_recs = [], [], [], [], [], [], []
            for case in dataset:
                res = await self.rag_service.retrieve(
                    query=case.query,
                    mode=mode,
                    top_k=max(10, top_k * 2),
                    rerank_top_n=top_k,
                    use_llm_hyde=False,
                )
                sources = [d.archive_path or d.source_file for d in res.ranked_documents]
                texts = [d.content for d in res.ranked_documents]

                r_val = recall_at_k(sources, case.expected_sources, k=top_k)
                hits.append(hit_rate_at_k(sources, case.expected_sources, k=top_k))
                recalls.append(r_val)
                precs.append(precision_at_k(sources, case.expected_sources, k=top_k))
                mrrs.append(mean_reciprocal_rank(sources, case.expected_sources))
                ndcgs.append(ndcg_at_k(sources, case.expected_sources, k=top_k))
                c_precs.append(context_precision(texts, case.expected_keywords))
                c_recs.append(context_recall(texts, case.expected_keywords))

                if mode == "tri_modal":
                    tri_modal_category_recalls.setdefault(case.category, []).append(r_val)

            n = max(1, len(dataset))
            agg = ModeAggregateMetrics(
                mode=mode,
                cases_evaluated=len(dataset),
                hit_rate_at_5=round(sum(hits) / n, 4),
                recall_at_5=round(sum(recalls) / n, 4),
                precision_at_5=round(sum(precs) / n, 4),
                mrr=round(sum(mrrs) / n, 4),
                ndcg_at_5=round(sum(ndcgs) / n, 4),
                context_precision=round(sum(c_precs) / n, 4),
                context_recall=round(sum(c_recs) / n, 4),
            )
            ablation_results.append(agg)

            # Publish gauges to Prometheus
            for metric_name in (
                "hit_rate_at_5",
                "recall_at_5",
                "precision_at_5",
                "mrr",
                "ndcg_at_5",
                "context_precision",
                "context_recall",
            ):
                self._registry.record_eval_metric(
                    suite="nexus_7format_golden",
                    mode=mode,
                    metric=metric_name,
                    value=float(getattr(agg, metric_name)),
                )

        # End-to-End Agent Evaluation on tri_modal mode
        faith_scores, cit_scores, rel_scores = [], [], []
        case_details: list[dict[str, Any]] = []
        for idx, case in enumerate(dataset):
            turn = await self.agent.run_turn(
                user_id="eval_runner",
                session_id=f"eval-case-{idx}",
                query=case.query,
                forced_mode="tri_modal",
            )
            cited = [c.archive_path or c.source_file for c in turn.citations]
            c_acc = citation_accuracy(cited, case.expected_sources)
            a_rel = answer_relevancy(case.query, turn.answer, case.expected_keywords)
            r5 = recall_at_k(cited, case.expected_sources, k=top_k)

            faith_scores.append(turn.faithfulness_score)
            cit_scores.append(c_acc)
            rel_scores.append(a_rel)
            case_details.append(
                {
                    "id": case.id,
                    "category": case.category,
                    "recall_at_5": r5,
                    "faithfulness": turn.faithfulness_score,
                    "citation_accuracy": c_acc,
                    "answer_relevancy": a_rel,
                    "cited_sources": cited[:3],
                    "graph_entities": turn.graph_entities[:5],
                    "resources_activated": turn.telemetry.resources_activated,
                }
            )

        n_cases = max(1, len(dataset))
        avg_faith = round(sum(faith_scores) / n_cases, 4)
        avg_cit = round(sum(cit_scores) / n_cases, 4)
        avg_rel = round(sum(rel_scores) / n_cases, 4)

        self._registry.record_eval_metric("nexus_7format_golden", "agent_e2e", "faithfulness", avg_faith)
        self._registry.record_eval_metric("nexus_7format_golden", "agent_e2e", "citation_accuracy", avg_cit)
        self._registry.record_eval_metric("nexus_7format_golden", "agent_e2e", "answer_relevancy", avg_rel)

        per_cat = {
            cat: round(sum(vals) / len(vals), 4)
            for cat, vals in sorted(tri_modal_category_recalls.items())
        }
        return RAGEvalReport(
            ablation=ablation_results,
            agent_e2e=EndToEndAgentMetrics(
                cases_evaluated=len(dataset),
                avg_faithfulness=avg_faith,
                avg_citation_accuracy=avg_cit,
                avg_answer_relevancy=avg_rel,
                per_category_recall_at_5=per_cat,
            ),
            case_details=case_details,
        )


def render_markdown_report(report: RAGEvalReport) -> str:
    lines = [
        f"# RAG Evaluation & 4-Way Ablation Report (`{report.suite_name}`)",
        "",
        f"- **Generated At:** `{report.generated_at}`",
        f"- **Golden Cases Evaluated:** `{report.agent_e2e.cases_evaluated}` (7 extensions + OCR + nested ZIP + 2-hop GraphRAG)",
        "",
        "## 1. Retrieval Ablation Benchmark (BM25 vs Vector vs Hybrid vs Tri-Modal GraphRAG)",
        "",
        "| Mode | Hit@5 | Recall@5 | Precision@5 | MRR | NDCG@5 | Context Precision | Context Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report.ablation:
        lines.append(
            f"| **{row.mode}** | {row.hit_rate_at_5:.4f} | {row.recall_at_5:.4f} | "
            f"{row.precision_at_5:.4f} | {row.mrr:.4f} | {row.ndcg_at_5:.4f} | "
            f"{row.context_precision:.4f} | {row.context_recall:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. End-to-End Agent Quality (RAGAS-Style)",
            "",
            "| Metric | Score |",
            "| :--- | :---: |",
            f"| **Atomic Faithfulness** | `{report.agent_e2e.avg_faithfulness:.4f}` |",
            f"| **Citation Accuracy** | `{report.agent_e2e.avg_citation_accuracy:.4f}` |",
            f"| **Answer Relevancy** | `{report.agent_e2e.avg_answer_relevancy:.4f}` |",
            "",
            "## 3. Recall@5 by Challenge Category (Tri-Modal)",
            "",
            "| Category | Recall@5 |",
            "| :--- | :---: |",
        ]
    )
    for cat, score in report.agent_e2e.per_category_recall_at_5.items():
        lines.append(f"| `{cat}` | `{score:.4f}` |")

    lines.extend(
        [
            "",
            "## 4. Per-Case Verification Matrix",
            "",
            "| Case | Category | Recall@5 | Faithfulness | Answer Relevancy | Top Cited Sources |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for item in report.case_details:
        cites = ", ".join(item["cited_sources"]) or "none"
        lines.append(
            f"| `{item['id']}` | `{item['category']}` | {item['recall_at_5']:.2f} | "
            f"{item['faithfulness']:.2f} | {item['answer_relevancy']:.2f} | `{cites}` |"
        )
    lines.append("")
    return "\n".join(lines)


def save_report(report: RAGEvalReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "rag_eval_report.json"
    md_path = output_dir / "rag_eval_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


async def _run_via_http(base_url: str, output_dir: Path) -> None:
    async with httpx.AsyncClient(timeout=420.0) as client:
        resp = await client.post(f"{base_url.rstrip('/')}/v1/eval/run")
        resp.raise_for_status()
        report = RAGEvalReport.model_validate(resp.json())
    json_path, md_path = save_report(report, output_dir)
    print(render_markdown_report(report))
    print(f"Saved JSON report to {json_path}")
    print(f"Saved Markdown report to {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG Evaluation & 4-Way Ablation Benchmark")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Live API base URL")
    parser.add_argument("--output-dir", default="reports", help="Directory for JSON/MD reports")
    args = parser.parse_args()
    asyncio.run(_run_via_http(args.base_url, Path(args.output_dir)))


if __name__ == "__main__":
    main()
