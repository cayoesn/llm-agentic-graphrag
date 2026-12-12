"""Multi-format document ingestion, ONNX OCR, safe ZIP unpacking, and semantic chunking."""

from app.ingestion.chunker import SemanticLayoutChunker
from app.ingestion.extractors import SUPPORTED_EXTENSIONS, DocumentExtractorRegistry
from app.ingestion.models import (
    DocumentChunk,
    ExtractedDocument,
    ExtractedPage,
    ExtractedZipEntry,
    IngestionJobRecord,
    IngestionReport,
    OCRResult,
)
from app.ingestion.ocr import OCREngine, RapidOCREngine
from app.ingestion.zip_guard import ZipSafetyGuard, ZipSecurityError

__all__ = [
    "DocumentChunk",
    "DocumentExtractorRegistry",
    "ExtractedDocument",
    "ExtractedPage",
    "ExtractedZipEntry",
    "IngestionJobRecord",
    "IngestionReport",
    "OCREngine",
    "OCRResult",
    "RapidOCREngine",
    "SUPPORTED_EXTENSIONS",
    "SemanticLayoutChunker",
    "ZipSafetyGuard",
    "ZipSecurityError",
]
