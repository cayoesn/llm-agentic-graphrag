"""Generates the curated 7-extension Nexus Cloud demo corpus (including scanned PDF, PNG OCR, and nested ZIP)."""

import io
import zipfile
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation


def _load_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _render_ocr_png(lines: list[str], width: int = 1350, height: int = 480) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(28)
    y = 60
    for line in lines:
        draw.text((60, y), line, fill=(10, 10, 10), font=font)
        y += 85
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_native_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        (
            "Nexus Cloud Platform — Architecture & Reliability Policy\n\n"
            "1. Regional Failover Rule (Code NX-4091):\n"
            "When error code NX-4091 occurs on Project Helios, the Gateway must trigger automatic\n"
            "multi-region failover within 15 seconds to preserve the 99.99% availability SLA.\n\n"
            "2. Rate Limiting Rule (Code NX-4290):\n"
            "API tenants exceeding 5000 requests per minute receive error NX-4290 with Retry-After.\n"
        ),
        fontsize=12,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 60),
        (
            "3. Zero-Trust Vault Governance:\n"
            "All production secrets are stored inside Zero-Trust Vault and audited quarterly by\n"
            "Compliance Squad in alignment with SOC2 and LGPD controls.\n"
        ),
        fontsize=12,
    )
    data = bytes(doc.tobytes())
    doc.close()
    return data


def _build_scanned_security_pdf() -> bytes:
    """Create a pure image-only PDF with zero text layer to exercise real RapidOCR ONNX."""
    png = _render_ocr_png(
        [
            "Scanned Security Directive SEC-7721",
            "All encryption keys must rotate every 30 days.",
            "Managed by Zero-Trust Vault.",
            "Audited by Compliance Squad.",
        ]
    )
    doc = pymupdf.open()
    page = doc.new_page(width=760, height=340)
    page.insert_image(pymupdf.Rect(20, 20, 740, 320), stream=png)
    data = bytes(doc.tobytes())
    doc.close()
    return data


def _build_incident_png() -> bytes:
    return _render_ocr_png(
        [
            "Incident Escalation Flow INC-501",
            "Alert Engine triggers PagerDuty Bridge.",
            "Escalates to SRE OnCall within 5 minutes.",
            "P1 post-mortem report is due in 48 hours.",
        ]
    )


def _build_vendor_contracts_docx() -> bytes:
    doc = DocxDocument()
    doc.add_heading("Nexus Cloud Vendor Contracts", level=1)
    doc.add_paragraph(
        "AlphaCloud provides managed Kubernetes infrastructure for Project Helios under a 99.99% uptime SLA."
    )
    doc.add_paragraph(
        "DataShield Corp provides immutable SOC2 audit logging for Zero-Trust Vault and reports to Compliance Squad."
    )
    table = doc.add_table(rows=4, cols=3)
    headers = ["Vendor", "Supported System", "Contractual SLA"]
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
    rows = [
        ("AlphaCloud", "Project Helios", "99.99%"),
        ("DataShield Corp", "Zero-Trust Vault", "99.95%"),
        ("VectorLabs", "Nexus Search", "99.90%"),
    ]
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_finops_xlsx() -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "MonthlyBudget"
    ws.append(["Service", "MonthlyUSD", "Owner", "CostCenter"])
    ws.append(["Nexus Search", 4200, "Platform Team", "CC-104"])
    ws.append(["Project Helios", 11800, "Marina Silva", "CC-201"])
    ws.append(["Zero-Trust Vault", 2900, "Security Committee", "CC-309"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_roadmap_pptx() -> bytes:
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Q4 2026 Engineering Ownership"
    s1.placeholders[1].text = (
        "Marina Silva owns Project Helios and reports to Security Committee.\n"
        "Carlos Mendes owns Nexus Search migration to OpenSearch and Neo4j GraphRAG."
    )
    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    s2.shapes.title.text = "Milestone M4-GraphRAG"
    s2.placeholders[1].text = (
        "Tri-Modal retrieval fusing OpenSearch BM25, HNSW kNN, and Neo4j GraphRAG ships in December 2026."
    )
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _build_nested_zip() -> bytes:
    badge_png = _render_ocr_png(
        [
            "Badge Policy ZT-304",
            "Hardware FIDO2 key is required for production deploy.",
            "Approved by Security Committee.",
        ],
        height=400,
    )
    legacy_docx = DocxDocument()
    legacy_docx.add_paragraph(
        "Legacy Tier-2 batch pipelines managed by Data Platform Squad enforce a 4-hour RPO and 1-hour RTO."
    )
    legacy_buf = io.BytesIO()
    legacy_docx.save(legacy_buf)

    api_md = (
        b"# Nexus API Guidelines\n\n"
        b"All REST endpoints require OAuth 2.1 PKCE bearer tokens and the X-Nexus-Tenant header.\n"
        b"Distributed traces must propagate W3C traceparent headers to OpenTelemetry and Arize Phoenix.\n"
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("nested/api_guidelines.md", api_md)
        zf.writestr("nested/badge_access.png", badge_png)
        zf.writestr("nested/legacy_sla.docx", legacy_buf.getvalue())
    return zip_buf.getvalue()


def generate_demo_corpus_bytes() -> dict[str, bytes]:
    """Return all 7 multi-format demo files (including scanned PDF, PNG, and nested ZIP) as bytes."""
    return {
        "01_architecture_policy.pdf": _build_native_pdf(),
        "02_scanned_security_memo.pdf": _build_scanned_security_pdf(),
        "03_incident_diagram.png": _build_incident_png(),
        "04_vendor_contracts.docx": _build_vendor_contracts_docx(),
        "05_finops_budget.xlsx": _build_finops_xlsx(),
        "06_q4_roadmap.pptx": _build_roadmap_pptx(),
        "07_onboarding_bundle.zip": _build_nested_zip(),
    }


def write_demo_corpus(output_dir: Path) -> list[Path]:
    """Write the 7-extension demo corpus to disk and return created paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for filename, payload in generate_demo_corpus_bytes().items():
        target = output_dir / filename
        target.write_bytes(payload)
        paths.append(target)
    return paths


if __name__ == "__main__":
    written = write_demo_corpus(Path("data/demo_corpus"))
    for p in written:
        print(f"Generated {p} ({p.stat().st_size} bytes)")
