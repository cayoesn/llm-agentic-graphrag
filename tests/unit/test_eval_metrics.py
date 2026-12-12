"""Unit tests for IR and RAGAS-style evaluation metrics."""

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


def test_ir_metrics_exact_calculations() -> None:
    retrieved = ["noise.txt", "01_architecture_policy.pdf", "04_vendor_contracts.docx", "extra.md"]
    expected = ["01_architecture_policy.pdf", "04_vendor_contracts.docx"]

    assert hit_rate_at_k(retrieved, expected, k=5) == 1.0
    assert recall_at_k(retrieved, expected, k=5) == 1.0
    assert precision_at_k(retrieved, expected, k=4) == 0.5
    assert mean_reciprocal_rank(retrieved, expected) == 0.5
    assert 0.6 < ndcg_at_k(retrieved, expected, k=5) < 0.8


def test_ragas_style_metrics() -> None:
    texts = ["Error NX-4091 requires 15 seconds failover.", "Unrelated noise."]
    kws = ["NX-4091", "15 seconds"]

    assert context_recall(texts, kws) == 1.0
    assert context_precision(texts, kws) == 1.0
    assert answer_relevancy("Failover for NX-4091?", "NX-4091 requires 15 seconds failover.", kws) >= 0.85
    assert citation_accuracy(["01_architecture_policy.pdf"], ["01_architecture_policy.pdf"]) == 1.0
