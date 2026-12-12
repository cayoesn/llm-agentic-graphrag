"""Unit tests for all 7+ document extractors including real RapidOCR ONNX on PNG and scanned PDF."""

import io
import zipfile

import pymupdf
import pytest
from docx import Document as DocxDocument
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

from app.ingestion.extractors import DocumentExtractorRegistry, UnsupportedFormatError
from app.ingestion.ocr import RapidOCREngine


def _render_text_png(text_lines: list[str], width: int = 900, height: int = 260) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    y = 30
    for line in text_lines:
        draw.text((30, y), line, fill=(0, 0, 0), font=font)
        y += 60
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_native_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=14)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf(png_bytes: bytes, add_blank_page: bool = True) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=300)
    page.insert_image(pymupdf.Rect(20, 20, 590, 260), stream=png_bytes)
    if add_blank_page:
        doc.new_page(width=612, height=300)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx() -> bytes:
    doc = DocxDocument()
    doc.add_paragraph("Vendor AlphaCloud provides Kubernetes infrastructure.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Vendor"
    table.cell(0, 1).text = "SLA"
    table.cell(1, 0).text = "AlphaCloud"
    table.cell(1, 1).text = "99.99%"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_xlsx() -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "FinOps"
    ws.append(["Service", "MonthlyUSD", "Owner"])
    ws.append(["Nexus Search", 4200, "Platform Team"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_pptx() -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Q4 Architecture Roadmap"
    slide.placeholders[1].text = "Deploy OpenSearch Hybrid Search and Neo4j GraphRAG."
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def test_all_seven_extensions_and_real_rapidocr_extraction() -> None:
    registry = DocumentExtractorRegistry(ocr_engine=RapidOCREngine())

    # 1. Native PDF
    pdf_docs = registry.extract(
        "policy.pdf",
        _make_native_pdf("Nexus Platform error code NX-4091 requires failover within 15 seconds."),
    )
    assert len(pdf_docs) == 1
    assert not pdf_docs[0].ocr_used
    assert "NX-4091" in pdf_docs[0].pages[0].text

    # 2. Image PNG with real ONNX OCR
    png_bytes = _render_text_png(["SECURITY MEMO NX-9988", "ROTATE KEYS EVERY 30 DAYS"])
    img_docs = registry.extract("memo.png", png_bytes)
    assert len(img_docs) == 1
    assert img_docs[0].ocr_used is True
    assert img_docs[0].avg_ocr_confidence is not None
    assert img_docs[0].avg_ocr_confidence > 0.5
    assert "NX-9988" in img_docs[0].pages[0].text.upper()

    # 3. Scanned PDF (image-only + blank page) triggering real RapidOCR
    scanned_pdf = _make_scanned_pdf(png_bytes, add_blank_page=True)
    scanned_docs = registry.extract("scanned_memo.pdf", scanned_pdf)
    assert len(scanned_docs) == 1
    assert scanned_docs[0].ocr_used is True
    assert len(scanned_docs[0].pages) == 2
    assert "ROTATE" in scanned_docs[0].pages[0].text.upper()
    assert scanned_docs[0].pages[1].text == ""

    # 4. DOCX (paragraphs + table)
    docx_docs = registry.extract("contracts.docx", _make_docx())
    assert "AlphaCloud" in docx_docs[0].pages[0].text
    assert "99.99%" in docx_docs[0].pages[0].text

    # 5. XLSX
    xlsx_docs = registry.extract("budget.xlsx", _make_xlsx())
    assert "Nexus Search" in xlsx_docs[0].pages[0].text
    assert "4200" in xlsx_docs[0].pages[0].text

    # 6. PPTX
    pptx_docs = registry.extract("roadmap.pptx", _make_pptx())
    assert "Neo4j GraphRAG" in pptx_docs[0].pages[0].text

    # 7. Markdown + HTML
    md_docs = registry.extract("guide.md", b"# API Guide\nUse bearer tokens.")
    html_docs = registry.extract("page.html", b"<html><script>bad()</script><body><p>Hello Nexus</p></body></html>")
    assert "bearer tokens" in md_docs[0].pages[0].text
    assert html_docs[0].pages[0].text == "Hello Nexus"

    # 8. ZIP bundle containing mixed formats including PNG for OCR
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("nested/guide.md", b"# Nested Guide\nZero-trust vault enabled.")
        zf.writestr("nested/badge.png", png_bytes)
        zf.writestr("nested/contracts.docx", _make_docx())
    zip_docs = registry.extract("bundle.zip", buf.getvalue())
    assert len(zip_docs) == 3
    archive_paths = {d.archive_path for d in zip_docs}
    assert "bundle.zip::nested/guide.md" in archive_paths
    assert "bundle.zip::nested/badge.png" in archive_paths
    png_in_zip = next(d for d in zip_docs if d.filename == "badge.png")
    assert png_in_zip.ocr_used is True


def test_unsupported_extension_raises_error() -> None:
    registry = DocumentExtractorRegistry(ocr_engine=RapidOCREngine())
    with pytest.raises(UnsupportedFormatError):
        registry.extract("binary.exe", b"\x00\x01\x02")
