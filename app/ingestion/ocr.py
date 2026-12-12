"""CPU-optimized ONNX OCR engine powered by RapidOCR with graceful error handling."""

import io
from typing import Any, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.ingestion.models import OCRResult
from app.observability.metrics import MetricsRegistry, metrics_registry

# Decompression bomb guard (~40 megapixels max per image)
Image.MAX_IMAGE_PIXELS = 40_000_000


class OCREngine(Protocol):
    """Protocol for pluggable OCR engines."""

    def extract_text(self, image_bytes: bytes) -> OCRResult:
        """Run OCR over raw image bytes and return extracted text and confidence."""
        ...


class RapidOCREngine:
    """Lazy-initialized RapidOCR ONNX Runtime engine (Apache 2.0, zero PyTorch dependency)."""

    def __init__(self, registry: MetricsRegistry | None = None) -> None:
        self._engine: Any | None = None
        self._registry = registry or metrics_registry

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract_text(self, image_bytes: bytes) -> OCRResult:
        if not image_bytes:
            return OCRResult(text="", confidence=0.0, engine="rapidocr-onnx")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb_img = img.convert("RGB")
                image_array = np.asarray(rgb_img)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            return OCRResult(text="", confidence=0.0, engine="rapidocr-onnx")

        engine = self._get_engine()
        result, _elapsed = engine(image_array)
        if not result:
            return OCRResult(text="", confidence=0.0, engine="rapidocr-onnx")

        lines: list[str] = []
        confidences: list[float] = []
        for item in result:
            # RapidOCR item structure: [bbox, text, confidence]
            if len(item) >= 3:
                text = str(item[1]).strip()
                conf = float(item[2])
                if text:
                    lines.append(text)
                    confidences.append(min(1.0, max(0.0, conf)))

        if not lines:
            return OCRResult(text="", confidence=0.0, engine="rapidocr-onnx")

        avg_conf = round(sum(confidences) / len(confidences), 4)
        self._registry.ocr_confidence_score.observe(avg_conf)
        return OCRResult(
            text="\n".join(lines),
            confidence=avg_conf,
            engine="rapidocr-onnx",
        )
