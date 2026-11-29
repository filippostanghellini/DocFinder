"""Tests for local OCR of scanned pages and images."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from docfinder.index.storage import SQLiteVectorStore
from docfinder.models import ChunkRecord, DocumentMetadata
from docfinder.web.app import app


def _scanned_pdf(tmp_path: Path) -> Path:
    """Build a one-page PDF containing only an image (no extractable text)."""
    import fitz
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (400, 120), "white")
    ImageDraw.Draw(img).text((30, 50), "FATTURA N. 42", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    pdf_path = tmp_path / "scan.pdf"
    pdf = fitz.open()
    page = pdf.new_page(width=480, height=180)
    page.insert_image(fitz.Rect(20, 20, 460, 160), stream=buf.getvalue())
    pdf.save(str(pdf_path))
    pdf.close()
    return pdf_path


class TestBuildChunksOcr:
    def test_scanned_page_gets_ocr_text(self, tmp_path, monkeypatch):
        from docfinder.ingestion import ocr
        from docfinder.ingestion.pdf_loader import build_chunks

        pdf_path = _scanned_pdf(tmp_path)
        monkeypatch.setattr(
            ocr, "recognize_page", lambda path, page, dpi=150: "FATTURA N. 42 con rinnovo"
        )

        chunks = list(build_chunks(pdf_path, modalities=["text", "image"]))
        scanned = [c for c in chunks if c.metadata.get("modality") == "pdf_page_image"]
        assert scanned, "expected a scanned-page chunk"
        assert "FATTURA" in scanned[0].text
        assert scanned[0].metadata.get("ocr") is True

    def test_ocr_disabled_keeps_placeholder(self, tmp_path):
        from docfinder.ingestion.pdf_loader import build_chunks

        pdf_path = _scanned_pdf(tmp_path)
        chunks = list(build_chunks(pdf_path, modalities=["text", "image"], ocr=False))
        scanned = [c for c in chunks if c.metadata.get("modality") == "pdf_page_image"]
        assert scanned
        assert scanned[0].text.startswith("[Scanned PDF page")
        assert "ocr" not in scanned[0].metadata

    def test_standalone_image_ocr(self, tmp_path, monkeypatch):
        from PIL import Image

        from docfinder.ingestion import ocr
        from docfinder.ingestion.pdf_loader import build_chunks

        png_path = tmp_path / "photo.png"
        Image.new("RGB", (60, 30), "white").save(png_path)
        monkeypatch.setattr(ocr, "recognize_image", lambda path: "scontrino del 12 marzo")

        chunks = list(build_chunks(png_path, modalities=["text", "image"]))
        assert chunks[0].text == "scontrino del 12 marzo"
        assert chunks[0].metadata.get("ocr") is True


class TestReprocessScanned:
    def test_reprocess_scanned_endpoint_runs_job(self, tmp_path, monkeypatch):
        from docfinder.web import app as webapp

        txt_path = tmp_path / "doc.txt"
        txt_path.write_text("contenuto testuale", encoding="utf-8")

        db_path = tmp_path / "ocr.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(path=txt_path, title="doc", sha256="sha1", mtime=1.0, size=5)
        chunks = [
            ChunkRecord(
                document_path=txt_path,
                index=0,
                text="[Scanned PDF page 1 - doc]",
                metadata={"title": "doc", "page": 1, "modality": "pdf_page_image"},
            )
        ]
        store.upsert_document(doc, chunks, np.zeros((1, 4), dtype="float32"))
        store.close()

        fake_embedder = MagicMock()
        fake_embedder.dimension = 4
        fake_embedder.embed.return_value = np.zeros((1, 4))
        monkeypatch.setattr(webapp, "_get_embedder", lambda: fake_embedder)

        client = TestClient(app)
        resp = client.post("/index/reprocess-scanned", params={"db": str(db_path)})
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert resp.json()["queued"] >= 1

        status = {}
        for _ in range(50):
            status = client.get(f"/index/status/{job_id}").json()
            if status.get("status") in ("complete", "error"):
                break
        assert status["status"] == "complete", status
        assert status["processed"] >= 1

        store = SQLiteVectorStore(db_path, dimension=4)
        try:
            meta = json.loads(
                store.connection.execute("SELECT metadata FROM chunks LIMIT 1").fetchone()[
                    "metadata"
                ]
            )
            assert meta.get("modality") != "pdf_page_image"
        finally:
            store.close()


class TestOcrWithoutVisionModality:
    def test_scanned_page_ocr_as_text_chunks_when_image_modality_off(self, tmp_path, monkeypatch):
        from docfinder.ingestion import ocr
        from docfinder.ingestion.pdf_loader import build_chunks

        pdf_path = _scanned_pdf(tmp_path)
        monkeypatch.setattr(
            ocr, "recognize_page", lambda path, page, dpi=150: "FATTURA N. 42 rinnovo"
        )

        chunks = list(build_chunks(pdf_path, modalities=["text"]))
        scanned = [c for c in chunks if c.metadata.get("ocr")]
        assert scanned, "expected an OCR text chunk even without the image modality"
        assert scanned[0].metadata["modality"] == "text"
        assert "FATTURA" in scanned[0].text
