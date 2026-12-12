"""Information Retrieval (Hit@K, Recall@K, Precision@K, MRR, NDCG@K) and RAGAS-style evaluation metrics."""

import math
import re
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{2,}")


def _matches_expected(retrieved_source: str, expected_sources: Sequence[str]) -> bool:
    low = retrieved_source.lower()
    return any(exp.lower() in low or low in exp.lower() for exp in expected_sources)


def hit_rate_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int = 5) -> float:
    if not expected_sources:
        return 1.0
    top_k = retrieved_sources[:k]
    return 1.0 if any(_matches_expected(src, expected_sources) for src in top_k) else 0.0


def recall_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int = 5) -> float:
    if not expected_sources:
        return 1.0
    top_k = [s.lower() for s in retrieved_sources[:k]]
    found = sum(1 for exp in expected_sources if any(exp.lower() in s or s in exp.lower() for s in top_k))
    return round(found / len(expected_sources), 4)


def precision_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int = 5) -> float:
    top_k = retrieved_sources[:k]
    if not top_k:
        return 0.0
    relevant = sum(1 for src in top_k if _matches_expected(src, expected_sources))
    return round(relevant / len(top_k), 4)


def mean_reciprocal_rank(retrieved_sources: Sequence[str], expected_sources: Sequence[str]) -> float:
    for rank, src in enumerate(retrieved_sources, start=1):
        if _matches_expected(src, expected_sources):
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int = 5) -> float:
    if not expected_sources:
        return 1.0
    top_k = retrieved_sources[:k]
    dcg = 0.0
    matched_expected: set[int] = set()
    for rank, src in enumerate(top_k, start=1):
        rel = 0.0
        for idx, exp in enumerate(expected_sources):
            if idx not in matched_expected and (exp.lower() in src.lower() or src.lower() in exp.lower()):
                rel = 1.0
                matched_expected.add(idx)
                break
        if rel > 0.0:
            dcg += rel / math.log2(rank + 1)

    ideal_hits = min(k, len(expected_sources))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def context_recall(retrieved_texts: Sequence[str], expected_keywords: Sequence[str]) -> float:
    if not expected_keywords:
        return 1.0
    combined = " ".join(retrieved_texts).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return round(hits / len(expected_keywords), 4)


def context_precision(retrieved_texts: Sequence[str], expected_keywords: Sequence[str]) -> float:
    if not retrieved_texts or not expected_keywords:
        return 0.0
    precisions: list[float] = []
    relevant_so_far = 0
    for idx, text in enumerate(retrieved_texts, start=1):
        low = text.lower()
        if any(kw.lower() in low for kw in expected_keywords):
            relevant_so_far += 1
            precisions.append(relevant_so_far / idx)
    return round(sum(precisions) / len(precisions), 4) if precisions else 0.0


def answer_relevancy(query: str, answer: str, expected_keywords: Sequence[str]) -> float:
    if not answer.strip():
        return 0.0
    ans_low = answer.lower()
    kw_score = (
        sum(1 for kw in expected_keywords if kw.lower() in ans_low) / len(expected_keywords)
        if expected_keywords
        else 1.0
    )
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    a_tokens = set(_TOKEN_RE.findall(ans_low))
    q_overlap = len(q_tokens.intersection(a_tokens)) / max(1, len(q_tokens))
    return round(min(1.0, (0.75 * kw_score) + (0.25 * q_overlap)), 4)


def citation_accuracy(cited_sources: Sequence[str], expected_sources: Sequence[str]) -> float:
    if not expected_sources:
        return 1.0
    if not cited_sources:
        return 0.0
    hits = sum(1 for c in cited_sources if _matches_expected(c, expected_sources))
    return round(hits / len(cited_sources), 4)
