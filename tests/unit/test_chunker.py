"""Unit tests for SemanticLayoutChunker provenance, blank-page handling, and deduplication."""

from app.ingestion.chunker import SemanticLayoutChunker
from app.ingestion.models import ExtractedDocument, ExtractedPage


def test_chunker_skips_blank_pages_and_deduplicates() -> None:
    doc = ExtractedDocument(
        doc_id="doc-abc123",
        filename="scanned.pdf",
        extension=".pdf",
        archive_path="bundle.zip::scanned.pdf",
        sha256="deadbeef",
        pages=[
            ExtractedPage(page_number=1, text="Paragraph one about Nexus Cloud.", ocr_used=True, ocr_confidence=0.94),
            ExtractedPage(page_number=2, text="   \n  ", ocr_used=True, ocr_confidence=0.0),
            ExtractedPage(page_number=3, text="Paragraph one about Nexus Cloud.", ocr_used=False),
            ExtractedPage(page_number=4, text="Distinct content on page four.", ocr_used=False),
        ],
    )
    chunker = SemanticLayoutChunker(chunk_size=120, chunk_overlap=20)
    chunks, dedup = chunker.chunk(doc)

    assert dedup == 1
    assert len(chunks) == 2
    assert all(c.content.strip() for c in chunks)
    assert all(c.display_source == "bundle.zip::scanned.pdf" for c in chunks)
    assert any(c.page_number == 1 and c.ocr_used for c in chunks)
    assert all(c.page_number != 2 for c in chunks)
    assert any(c.page_number == 4 and not c.ocr_used for c in chunks)
