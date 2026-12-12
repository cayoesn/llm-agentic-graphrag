"""Integration test executing the full 10-case RAG Evaluation & 4-Way Ablation Suite over all 7 formats."""

from pathlib import Path

from httpx import AsyncClient

from eval.dataset_generator import generate_demo_corpus_bytes
from eval.runner import RAGEvalReport, render_markdown_report, save_report


async def test_rag_eval_suite_and_four_way_ablation(hermetic_client: AsyncClient, tmp_path: Path) -> None:
    for filename, payload in generate_demo_corpus_bytes().items():
        resp = await hermetic_client.post(
            "/v1/ingest/upload",
            files={"file": (filename, payload, "application/octet-stream")},
        )
        assert resp.status_code == 200

    eval_resp = await hermetic_client.post("/v1/eval/run")
    assert eval_resp.status_code == 200

    report = RAGEvalReport.model_validate(eval_resp.json())
    modes = {row.mode: row for row in report.ablation}
    assert set(modes.keys()) == {"bm25_only", "vector_only", "hybrid", "tri_modal"}

    tri = modes["tri_modal"]
    assert tri.hit_rate_at_5 >= 0.90
    assert tri.recall_at_5 >= 0.90
    assert tri.mrr >= 0.75
    assert report.agent_e2e.avg_faithfulness >= 0.80
    assert report.agent_e2e.avg_answer_relevancy >= 0.75

    # Verify Markdown & JSON report generation
    json_path, md_path = save_report(report, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    md = render_markdown_report(report)
    assert "tri_modal" in md
    assert "ocr_scanned_pdf" in md
    assert "zip_nested_ocr" in md
    assert "graph_multihop" in md

    # Verify Prometheus exported the eval gauges
    prom = await hermetic_client.get("/metrics")
    assert 'rag_eval_metric_gauge{metric="recall_at_5",mode="tri_modal"' in prom.text
