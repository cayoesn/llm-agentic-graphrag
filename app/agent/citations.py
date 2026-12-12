"""Citation builder, guarantee enforcement, and inline Atomic Claim Faithfulness verifier."""

import re
from collections.abc import Sequence

from app.agent.state import Citation
from app.rag.models import RankedDocument

_CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTENT_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{3,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        "based", "according", "com", "base", "nos", "das", "dos", "para", "que", "uma", "por",
        "sobre", "como", "entre", "documentos", "recuperados", "contexto", "registrado", "sources",
        "fontes", "memoria", "memory", "user", "usuario",
    }
)


def build_citations(ranked_docs: Sequence[RankedDocument]) -> list[Citation]:
    citations: list[Citation] = []
    for doc in ranked_docs:
        citations.append(
            Citation(
                chunk_id=doc.chunk_id,
                source_file=doc.source_file,
                archive_path=doc.archive_path,
                page_number=doc.page_number,
                label=doc.citation_label,
                excerpt=doc.compressed_content[:260],
                ocr_used=doc.ocr_used,
                channels=list(doc.channels),
            )
        )
    return citations


def ensure_citations_present(answer: str, citations: Sequence[Citation]) -> str:
    """Guarantee that answers grounded in RAG documents always carry explicit source citations."""
    if not citations:
        return answer
    if any(f"[{c.label}]" in answer or c.source_file in answer for c in citations):
        return answer
    labels = ", ".join(f"[{c.label}]" for c in citations[:3])
    return f"{answer.rstrip()}\n\nSources: {labels}"


def compute_atomic_faithfulness(
    answer: str,
    context_texts: Sequence[str],
    memory_text: str = "",
) -> float:
    """Decompose answer into atomic claims and measure support ratio against retrieved context + memory."""
    cleaned = answer.strip()
    if not cleaned:
        return 0.0

    evidence_pool = " ".join([*context_texts, memory_text]).lower()
    evidence_tokens = {
        tok for tok in _CONTENT_TOKEN_RE.findall(evidence_pool) if tok not in _STOPWORDS
    }
    if not evidence_tokens:
        return 1.0 if "não encontrei" in cleaned.lower() or "insufficient" in cleaned.lower() else 0.5

    raw_claims = [
        line.lstrip("-*• ").strip()
        for line in _CLAIM_SPLIT_RE.split(cleaned)
        if line.strip() and not line.strip().lower().startswith(("sources:", "fontes:", "com base"))
    ]
    if not raw_claims:
        return 1.0

    supported_scores: list[float] = []
    for claim in raw_claims:
        # Remove bracketed citation tags before scoring lexical support
        no_tags = re.sub(r"\[[^\]]+\]", "", claim).lower()
        claim_tokens = {tok for tok in _CONTENT_TOKEN_RE.findall(no_tags) if tok not in _STOPWORDS}
        if not claim_tokens:
            continue
        overlap_ratio = len(claim_tokens.intersection(evidence_tokens)) / len(claim_tokens)
        supported_scores.append(1.0 if overlap_ratio >= 0.45 else overlap_ratio / 0.45)

    if not supported_scores:
        return 1.0
    return round(min(1.0, max(0.0, sum(supported_scores) / len(supported_scores))), 4)
