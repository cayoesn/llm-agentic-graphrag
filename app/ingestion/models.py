"""Typed Pydantic v2 models for multi-format OCR ingestion and chunk provenance."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class OCRResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    engine: str = "rapidocr-onnx"


class ExtractedZipEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    filename: str
    archive_path: str
    content: bytes
    depth: int = 1


class ExtractedPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    text: str
    ocr_used: bool = False
    ocr_confidence: float | None = None


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    extension: str
    archive_path: str | None = None
    pages: list[ExtractedPage] = Field(default_factory=list)
    sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def ocr_used(self) -> bool:
        return any(page.ocr_used for page in self.pages)

    @property
    def avg_ocr_confidence(self) -> float | None:
        confs = [p.ocr_confidence for p in self.pages if p.ocr_used and p.ocr_confidence is not None]
        if not confs:
            return None
        return round(sum(confs) / len(confs), 4)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_file: str
    archive_path: str | None = None
    extension: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    content: str
    ocr_used: bool = False
    ocr_confidence: float | None = None
    sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def display_source(self) -> str:
        return self.archive_path or self.source_file


class IngestionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    files_processed: int = 0
    ocr_files_count: int = 0
    chunks_created: int = 0
    chunks_deduplicated: int = 0
    entities_extracted: int = 0
    relations_extracted: int = 0
    extensions_seen: list[str] = Field(default_factory=list)
    failed_files: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


class IngestionJobRecord(BaseModel):
    job_id: str
    filename: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    report: IngestionReport | None = None
