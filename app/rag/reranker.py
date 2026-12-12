"""Tri-Modal RRF, O(N log K) Min-Heap Contextual Re-Ranker, and O(S log M) Chronological Compression."""

import heapq
import re
from collections.abc import Sequence

from app.rag.models import RankedDocument, SearchHit

_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class ContextualReranker:
    """Enterprise Tri-Modal Fusion (BM25 + kNN + GraphRAG), Min-Heap Reranker, and Compressor."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k

    def tri_modal_rrf(
        self,
        bm25_hits: Sequence[SearchHit],
        knn_hits: Sequence[SearchHit],
        graph_hits: Sequence[SearchHit] = (),
        weights: tuple[float, float, float] = (1.0, 1.0, 0.9),
        top_n: int = 10,
        k: int | None = None,
    ) -> list[RankedDocument]:
        """Fuse lexical BM25, dense kNN, and Neo4j GraphRAG rankings via Weighted RRF.

        Formula:
            RRF(d) = sum_{m in {BM25, kNN, Graph}} w_m / (k + rank_m(d))

        Complexity:
            Time: O(D + S + G + N log K) using heapq.nlargest instead of O(N log N) full sort.
        """
        rrf_k = k if k is not None else self.rrf_k
        w_bm25, w_knn, w_graph = weights

        fused_scores: dict[str, float] = {}
        hit_store: dict[str, SearchHit] = {}
        channels_map: dict[str, list[str]] = {}

        def _accumulate(hits: Sequence[SearchHit], weight: float, label: str) -> None:
            if weight <= 0.0:
                return
            for rank_idx, hit in enumerate(hits, start=1):
                cid = hit.chunk_id
                hit_store.setdefault(cid, hit)
                fused_scores[cid] = fused_scores.get(cid, 0.0) + (weight / (rrf_k + rank_idx))
                ch = channels_map.setdefault(cid, [])
                if label not in ch:
                    ch.append(label)

        _accumulate(bm25_hits, w_bm25, "bm25")
        _accumulate(knn_hits, w_knn, "knn")
        _accumulate(graph_hits, w_graph, "graph")

        if not fused_scores or top_n <= 0:
            return []

        candidates: list[RankedDocument] = []
        for cid, rrf_score in fused_scores.items():
            hit = hit_store[cid]
            candidates.append(
                RankedDocument(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    source_file=hit.source_file,
                    archive_path=hit.archive_path,
                    page_number=hit.page_number,
                    content=hit.content,
                    compressed_content=hit.content,
                    original_score=round(hit.score, 6),
                    rrf_score=round(rrf_score, 6),
                    rerank_score=round(rrf_score, 6),
                    channels=channels_map[cid],
                    ocr_used=hit.ocr_used,
                    metadata=hit.metadata,
                )
            )

        return heapq.nlargest(top_n, candidates, key=lambda d: d.rrf_score)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RankedDocument],
        top_n: int = 5,
        compress: bool = True,
        max_sentences: int = 4,
    ) -> list[RankedDocument]:
        """Contextual re-ranking with multi-channel bonus and O(N log K) heap selection."""
        if not candidates or top_n <= 0:
            return []

        q_terms = set(_WORD_RE.findall(query.lower()))
        num_q = max(1, len(q_terms))
        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0

        rescored: list[RankedDocument] = []
        for doc in candidates:
            doc_terms = set(_WORD_RE.findall(doc.content.lower()))
            lexical_overlap = len(q_terms.intersection(doc_terms)) / num_q if q_terms else 0.5
            norm_rrf = doc.rrf_score / max_rrf
            # Multi-channel corroboration bonus (confirmed by lexical + semantic + graph)
            channel_bonus = min(0.15, 0.05 * max(0, len(doc.channels) - 1))
            final_score = round(min(1.0, (0.55 * norm_rrf) + (0.35 * lexical_overlap) + channel_bonus), 6)

            compressed = (
                self.compress_context(query, doc.content, max_sentences=max_sentences)
                if compress
                else doc.content
            )
            rescored.append(
                doc.model_copy(
                    update={
                        "rerank_score": final_score,
                        "compressed_content": compressed,
                    }
                )
            )

        return heapq.nlargest(top_n, rescored, key=lambda d: d.rerank_score)

    @staticmethod
    def compress_context(query: str, document_text: str, max_sentences: int = 4) -> str:
        """Select top-M query-relevant sentences in O(S log M) while preserving original order."""
        cleaned = document_text.strip()
        if not cleaned:
            return ""

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        if len(sentences) <= max_sentences:
            return cleaned

        q_terms = set(_WORD_RE.findall(query.lower()))
        scored: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(sentences):
            s_terms = set(_WORD_RE.findall(sent.lower()))
            overlap = float(len(q_terms.intersection(s_terms))) if q_terms else 0.0
            scored.append((overlap, idx, sent))

        top_sents = heapq.nlargest(max_sentences, scored, key=lambda x: (x[0], -x[1]))
        top_sents.sort(key=lambda x: x[1])
        return " ".join(item[2] for item in top_sents)
