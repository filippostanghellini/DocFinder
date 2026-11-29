"""Local OCR (RapidOCR ONNX) for scanned PDF pages and standalone images.

The engine is loaded lazily and per-process: when the optional dependency is
missing, ``recognize_*`` return an empty string and callers keep their
placeholder text — indexing never fails because OCR is unavailable.
"""

from __future__ import annotations

import importlib.util
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Minimum characters of OCR output before it is trusted as chunk text.
_MIN_OCR_CHARS = 20

_engine = None
_engine_failed = False


def _ensure_engine():
    global _engine, _engine_failed
    if _engine is not None:
        return _engine
    if _engine_failed:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
        logger.info("RapidOCR engine loaded")
    except Exception as exc:  # pragma: no cover - environment-dependent
        _engine_failed = True
        logger.info("RapidOCR not available (%s); scans keep placeholder text", exc)
    return _engine


def ocr_installed() -> bool:
    """Cheap check for the OCR package, without loading the engine."""
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def ocr_available() -> bool:
    """True when the OCR engine can run in this process."""
    return _ensure_engine() is not None


def _join(result) -> str:
    if not result:
        return ""
    parts = []
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            parts.append(str(item[1]).strip())
    text = " ".join(p for p in parts if p)
    return text if len(text) >= _MIN_OCR_CHARS else ""


def recognize_image(path: Path) -> str:
    """OCR a standalone image file; empty string when unavailable."""
    engine = _ensure_engine()
    if engine is None:
        return ""
    try:
        result, _ = engine(str(path))
        return _join(result)
    except Exception:  # pragma: no cover - defensive
        logger.exception("OCR failed for %s", path)
        return ""


def recognize_page(path: Path, page_num: int, *, dpi: int = 150) -> str:
    """Render one PDF page and OCR it; empty string when unavailable."""
    engine = _ensure_engine()
    if engine is None:
        return ""
    try:
        from docfinder.ingestion.pdf_loader import render_pdf_page_image

        image = render_pdf_page_image(Path(path), page_num, dpi=dpi)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        result, _ = engine(buf.getvalue())
        return _join(result)
    except Exception:  # pragma: no cover - defensive
        logger.exception("OCR failed for %s page %s", path, page_num)
        return ""
