"""Multi-format document extractors covering 7+ extensions including OCR and recursive ZIP archives."""

import csv
import hashlib
import io
import uuid
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation

from app.ingestion.models import ExtractedDocument, ExtractedPage
from app.ingestion.ocr import OCREngine, RapidOCREngine
from app.ingestion.zip_guard import ZipSafetyGuard
from app.observability.metrics import MetricsRegistry, metrics_registry
from app.observability.tracing import get_tracer

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".tiff", ".tif"})
TEXT_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".html", ".htm"})
SPREADSHEET_EXTENSIONS: frozenset[str] = frozenset({".xlsx", ".csv"})
SUPPORTED_EXTENSIONS: frozenset[str] = (
    frozenset({".pdf", ".docx", ".pptx", ".zip"})
    | IMAGE_EXTENSIONS
    | TEXT_EXTENSIONS
    | SPREADSHEET_EXTENSIONS
)


class UnsupportedFormatError(ValueError):
    """Raised when a file extension is not supported by the ingestion registry."""


class DocumentExtractorRegistry:
    """Routes uploaded files to format-specific parsers with automatic ONNX OCR fallback."""

    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        zip_guard: ZipSafetyGuard | None = None,
        ocr_enabled: bool = True,
        min_pdf_text_chars: int = 25,
        registry: MetricsRegistry | None = None,
    ) -> None:
        self.ocr_engine = ocr_engine or RapidOCREngine(registry=registry)
        self.zip_guard = zip_guard or ZipSafetyGuard()
        self.ocr_enabled = ocr_enabled
        self.min_pdf_text_chars = min_pdf_text_chars
        self._registry = registry or metrics_registry
        self._tracer = get_tracer("llm-agentic-graphrag.ingestion")

    def extract(
        self,
        filename: str,
        content: bytes,
        archive_path: str | None = None,
    ) -> list[ExtractedDocument]:
        """Extract one or more documents (multiple when input is a .zip bundle)."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            self._registry.record_ingestion(extension=ext or "unknown", ocr_used=False, status="unsupported")
            raise UnsupportedFormatError(f"Unsupported extension '{ext}' for file '{filename}'.")

        if ext == ".zip":
            return self._extract_zip(filename=filename, content=content)

        with self._tracer.start_as_current_span("ingestion.extract") as span:
            span.set_attribute("file.name", filename)
            span.set_attribute("file.extension", ext)
            if archive_path:
                span.set_attribute("file.archive_path", archive_path)

            pages = self._dispatch_single(ext=ext, content=content)
            sha256 = hashlib.sha256(content).hexdigest()
            doc = ExtractedDocument(
                doc_id=f"doc-{uuid.uuid5(uuid.NAMESPACE_URL, f'{archive_path or filename}:{sha256}').hex[:12]}",
                filename=Path(filename).name,
                extension=ext,
                archive_path=archive_path,
                pages=pages,
                sha256=sha256,
                metadata={"size_bytes": len(content), "page_count": len(pages)},
            )
            span.set_attribute("file.ocr_used", doc.ocr_used)
            span.set_attribute("file.pages", len(pages))
            self._registry.record_ingestion(extension=ext, ocr_used=doc.ocr_used, status="success")
            return [doc]

    def _extract_zip(self, filename: str, content: bytes) -> list[ExtractedDocument]:
        with self._tracer.start_as_current_span("ingestion.zip.unpack") as span:
            span.set_attribute("zip.name", filename)
            entries = self.zip_guard.safe_extract(zip_bytes=content, root_name=Path(filename).name)
            span.set_attribute("zip.entries_count", len(entries))
            self._registry.record_ingestion(extension=".zip", ocr_used=False, status="success")

        documents: list[ExtractedDocument] = []
        for entry in entries:
            ext = Path(entry.filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS or ext == ".zip":
                continue
            documents.extend(
                self.extract(
                    filename=entry.filename,
                    content=entry.content,
                    archive_path=entry.archive_path,
                )
            )
        return documents

    def _dispatch_single(self, ext: str, content: bytes) -> list[ExtractedPage]:
        if ext == ".pdf":
            return self._extract_pdf(content)
        if ext in IMAGE_EXTENSIONS:
            return self._extract_image(content)
        if ext == ".docx":
            return self._extract_docx(content)
        if ext == ".xlsx":
            return self._extract_xlsx(content)
        if ext == ".csv":
            return self._extract_csv(content)
        if ext == ".pptx":
            return self._extract_pptx(content)
        if ext in {".html", ".htm"}:
            return self._extract_html(content)
        return self._extract_plain_text(content)

    def _extract_pdf(self, content: bytes) -> list[ExtractedPage]:
        pages: list[ExtractedPage] = []
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            for idx, page in enumerate(pdf, start=1):
                native_text = page.get_text("text").strip()
                if len(native_text) >= self.min_pdf_text_chars:
                    pages.append(
                        ExtractedPage(
                            page_number=idx,
                            text=native_text,
                            ocr_used=False,
                            ocr_confidence=None,
                        )
                    )
                elif self.ocr_enabled:
                    with self._tracer.start_as_current_span("ingestion.ocr.pdf_page") as span:
                        span.set_attribute("page.number", idx)
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(200 / 72, 200 / 72))
                        ocr_res = self.ocr_engine.extract_text(pix.tobytes("png"))
                        span.set_attribute("ocr.confidence", ocr_res.confidence)
                        pages.append(
                            ExtractedPage(
                                page_number=idx,
                                text=ocr_res.text,
                                ocr_used=True,
                                ocr_confidence=ocr_res.confidence,
                            )
                        )
                else:
                    pages.append(ExtractedPage(page_number=idx, text=native_text, ocr_used=False))
        return pages

    def _extract_image(self, content: bytes) -> list[ExtractedPage]:
        if not self.ocr_enabled:
            return [ExtractedPage(page_number=1, text="", ocr_used=False)]
        with self._tracer.start_as_current_span("ingestion.ocr.image") as span:
            ocr_res = self.ocr_engine.extract_text(content)
            span.set_attribute("ocr.confidence", ocr_res.confidence)
            return [
                ExtractedPage(
                    page_number=1,
                    text=ocr_res.text,
                    ocr_used=True,
                    ocr_confidence=ocr_res.confidence,
                )
            ]

    def _extract_docx(self, content: bytes) -> list[ExtractedPage]:
        doc = DocxDocument(io.BytesIO(content))
        blocks: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                blocks.append(text)
        for table in doc.tables:
            rows_md: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows_md.append(" | ".join(cells))
            if rows_md:
                blocks.append("\n".join(rows_md))
        return [ExtractedPage(page_number=1, text="\n\n".join(blocks), ocr_used=False)]

    def _extract_xlsx(self, content: bytes) -> list[ExtractedPage]:
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        pages: list[ExtractedPage] = []
        try:
            for idx, sheet_name in enumerate(wb.sheetnames, start=1):
                ws = wb[sheet_name]
                rows = list(ws.iter_rows(values_only=True))
                if not rows:
                    continue
                headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
                lines = [f"## Sheet: {sheet_name}"]
                for row in rows[1:]:
                    pairs = [
                        f"{headers[i]}: {str(val).strip()}"
                        for i, val in enumerate(row)
                        if i < len(headers) and val is not None and str(val).strip()
                    ]
                    if pairs:
                        lines.append(" | ".join(pairs))
                pages.append(ExtractedPage(page_number=idx, text="\n".join(lines), ocr_used=False))
        finally:
            wb.close()
        return pages

    def _extract_csv(self, content: bytes) -> list[ExtractedPage]:
        text = self._decode_bytes(content)
        reader = csv.DictReader(io.StringIO(text))
        lines: list[str] = []
        for row in reader:
            pairs = [f"{k}: {v.strip()}" for k, v in row.items() if k and v and v.strip()]
            if pairs:
                lines.append(" | ".join(pairs))
        return [ExtractedPage(page_number=1, text="\n".join(lines), ocr_used=False)]

    def _extract_pptx(self, content: bytes) -> list[ExtractedPage]:
        prs = Presentation(io.BytesIO(content))
        pages: list[ExtractedPage] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()
                    if text:
                        parts.append(text)
                if shape.has_table:
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        if any(cells):
                            parts.append(" | ".join(cells))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"Notes: {notes}")
            pages.append(ExtractedPage(page_number=idx, text="\n".join(parts), ocr_used=False))
        return pages

    def _extract_html(self, content: bytes) -> list[ExtractedPage]:
        soup = BeautifulSoup(self._decode_bytes(content), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
        return [ExtractedPage(page_number=1, text="\n".join(lines), ocr_used=False)]

    def _extract_plain_text(self, content: bytes) -> list[ExtractedPage]:
        return [ExtractedPage(page_number=1, text=self._decode_bytes(content).strip(), ocr_used=False)]

    @staticmethod
    def _decode_bytes(content: bytes) -> str:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="replace")
