"""Layout-aware semantic chunker with full provenance metadata and SHA-256 deduplication."""

import hashlib
import re

from app.ingestion.models import DocumentChunk, ExtractedDocument

_PARAGRAPH_SPLIT = re.compile(r"\n{2,}")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class SemanticLayoutChunker:
    """Splits extracted pages into overlapping semantic chunks while skipping blanks and duplicates."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: ExtractedDocument) -> tuple[list[DocumentChunk], int]:
        """Chunk a document and return (unique_chunks, deduplicated_count)."""
        chunks: list[DocumentChunk] = []
        seen_hashes: set[str] = set()
        deduplicated = 0
        chunk_idx = 0

        for page in document.pages:
            cleaned = page.text.strip()
            if not cleaned:
                continue

            segments = self._split_text(cleaned)
            for seg in segments:
                normalized = re.sub(r"\s+", " ", seg).strip()
                if not normalized:
                    continue
                content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                if content_hash in seen_hashes:
                    deduplicated += 1
                    continue
                seen_hashes.add(content_hash)

                chunk_id = f"{document.doc_id}-p{page.page_number}-c{chunk_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        source_file=document.filename,
                        archive_path=document.archive_path,
                        extension=document.extension,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        content=seg.strip(),
                        ocr_used=page.ocr_used,
                        ocr_confidence=page.ocr_confidence,
                        sha256=content_hash,
                        metadata={
                            **document.metadata,
                            "display_source": document.archive_path or document.filename,
                        },
                    )
                )
                chunk_idx += 1

        return chunks, deduplicated

    def _split_text(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(para)
            else:
                units.extend(self._split_long_paragraph(para))

        assembled: list[str] = []
        current = ""
        for unit in units:
            if not current:
                current = unit
            elif len(current) + len(unit) + 2 <= self.chunk_size:
                current = f"{current}\n\n{unit}"
            else:
                assembled.append(current)
                overlap_tail = current[-self.chunk_overlap :].strip() if self.chunk_overlap > 0 else ""
                if overlap_tail and len(overlap_tail) + len(unit) + 1 <= self.chunk_size:
                    current = f"{overlap_tail} {unit}"
                else:
                    current = unit
        if current:
            assembled.append(current)
        return assembled

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]
        result: list[str] = []
        for sentence in sentences:
            if len(sentence) <= self.chunk_size:
                result.append(sentence)
            else:
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(sentence), step):
                    piece = sentence[start : start + self.chunk_size].strip()
                    if piece:
                        result.append(piece)
        return result
