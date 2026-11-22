"""Tests for the FastAPI web application."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from docfinder.index.storage import SQLiteVectorStore
from docfinder.web.app import _ensure_db_parent, _resolve_db_path, app

client = TestClient(app)


class TestHelperFunctions:
    """Tests for helper functions."""

    def test_resolve_db_path_with_none(self) -> None:
        """Returns default path when db is None."""
        result = _resolve_db_path(None)
        assert isinstance(result, Path)

    def test_resolve_db_path_with_path(self, tmp_path: Path) -> None:
        """Returns resolved path when db is provided."""
        db_path = tmp_path / "custom.db"
        result = _resolve_db_path(db_path)
        assert result == db_path

    def test_ensure_db_parent_creates_directory(self, tmp_path: Path) -> None:
        """Creates parent directory if it doesn't exist."""
        db_path = tmp_path / "subdir" / "test.db"
        assert not db_path.parent.exists()
        _ensure_db_parent(db_path)
        assert db_path.parent.exists()

    def test_format_size_label_matches_model_tiers(self) -> None:
        """Every RAG tier must have a size label (breaks on rename)."""
        from docfinder.rag.llm import MODEL_TIERS
        from docfinder.web.app import _format_size_label

        expected = {"Qwen3.5-9B": "~5.7 GB", "Qwen3.5-4B": "~2.7 GB", "Qwen3.5-2B": "~1.3 GB"}
        for spec in MODEL_TIERS:
            assert _format_size_label(spec) == expected[spec.name]


class TestSystemInfoEndpoint:
    """Tests for GET /system/info endpoint."""

    def test_system_info_contains_runtime_fields(self) -> None:
        """Returns memory + runtime backend/indexing details."""
        response = client.get("/system/info")
        assert response.status_code == 200
        data = response.json()
        assert "available_mb" in data
        assert "total_mb" in data
        assert "selected_backend" in data
        assert "selected_device" in data
        assert "indexing_mode" in data


class TestSearchEndpoint:
    """Tests for POST /search endpoint."""

    def test_search_empty_query(self) -> None:
        """Returns 400 for empty query."""
        response = client.post("/search", json={"query": "", "top_k": 10})
        assert response.status_code == 400
        assert "Empty query" in response.json()["detail"]

    def test_search_whitespace_query(self) -> None:
        """Returns 400 for whitespace-only query."""
        response = client.post("/search", json={"query": "   ", "top_k": 10})
        assert response.status_code == 400
        assert "Empty query" in response.json()["detail"]

    def test_search_database_not_found(self, tmp_path: Path) -> None:
        """Returns 404 when database doesn't exist."""
        db_path = tmp_path / "nonexistent.db"
        response = client.post("/search", json={"query": "test", "db": str(db_path), "top_k": 10})
        assert response.status_code == 404
        assert "Database not found" in response.json()["detail"]

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    @patch("docfinder.web.app.Searcher")
    def test_search_success(
        self,
        mock_searcher_class: MagicMock,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Returns search results on success."""
        from docfinder.index.search import SearchResult

        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store_class.return_value = mock_store

        # Use real SearchResult instead of MagicMock
        real_result = SearchResult(
            score=0.95,
            path="/path/to/doc.pdf",
            chunk_index=0,
            text="Test content",
            title="Test Document",
            metadata={},
        )

        mock_searcher = MagicMock()
        mock_searcher.search.return_value = [real_result]
        mock_searcher_class.return_value = mock_searcher

        response = client.post("/search", json={"query": "test", "db": str(db_path), "top_k": 10})
        assert response.status_code == 200
        assert "results" in response.json()

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    @patch("docfinder.web.app.Searcher")
    def test_search_clamps_top_k(
        self,
        mock_searcher_class: MagicMock,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Clamps top_k to valid range."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store_class.return_value = mock_store

        mock_searcher = MagicMock()
        mock_searcher.search.return_value = []
        mock_searcher_class.return_value = mock_searcher

        # Test with top_k > 50
        response = client.post("/search", json={"query": "test", "db": str(db_path), "top_k": 100})
        assert response.status_code == 200
        mock_searcher.search.assert_called_with(
            "test", top_k=50, folders=None, collection_ids=None, favorite=None, include_notes=False
        )

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    @patch("docfinder.web.app.Searcher")
    def test_search_passes_folder_filters(
        self,
        mock_searcher_class: MagicMock,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Passes selected folder filters to Searcher."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store_class.return_value = mock_store

        mock_searcher = MagicMock()
        mock_searcher.search.return_value = []
        mock_searcher_class.return_value = mock_searcher

        folders = ["/Users/test/articles", "/Users/test/posters"]
        response = client.post(
            "/search",
            json={"query": "test", "db": str(db_path), "top_k": 10, "folders": folders},
        )
        assert response.status_code == 200
        mock_searcher.search.assert_called_with(
            "test",
            top_k=10,
            folders=folders,
            collection_ids=None,
            favorite=None,
            include_notes=False,
        )

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    @patch("docfinder.web.app.Searcher")
    def test_search_stale_embedding_model_returns_409(
        self,
        mock_searcher_class: MagicMock,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A dimension mismatch surfaces as a 409 with guidance, not a raw 500."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 1024
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store_class.return_value = mock_store

        mock_searcher = MagicMock()
        mock_searcher.search.side_effect = ValueError(
            "Index vectors have 768 dimensions but the current embedding model produces "
            "1024. The index was built with a different embedding model - "
            "re-index your documents."
        )
        mock_searcher_class.return_value = mock_searcher

        response = client.post("/search", json={"query": "test", "db": str(db_path)})

        assert response.status_code == 409
        assert "re-index" in response.json()["detail"]


class TestSearchFoldersEndpoint:
    """Tests for GET /search/folders endpoint."""

    def test_search_folders_database_not_found(self, tmp_path: Path) -> None:
        """Returns empty folders list when DB is missing."""
        db_path = tmp_path / "missing.db"
        response = client.get(f"/search/folders?db={db_path}")
        assert response.status_code == 200
        assert response.json() == {"folders": []}

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_search_folders_success(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Returns indexed folder list with counts."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.list_indexed_directories.return_value = [
            {"path": "/Users/test/articles", "document_count": 7},
            {"path": "/Users/test/posters", "document_count": 2},
        ]
        mock_store_class.return_value = mock_store

        response = client.get(f"/search/folders?db={db_path}")
        assert response.status_code == 200
        assert response.json() == {
            "folders": [
                {"path": "/Users/test/articles", "document_count": 7},
                {"path": "/Users/test/posters", "document_count": 2},
            ]
        }


class TestOpenEndpoint:
    """Tests for POST /open endpoint."""

    def test_open_file_not_found(self, tmp_path: Path) -> None:
        """Returns 404 when file doesn't exist."""
        response = client.post("/open", json={"path": str(tmp_path / "nonexistent.pdf")})
        assert response.status_code == 404
        assert "File not found" in response.json()["detail"]

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only test")
    @patch("subprocess.Popen")
    def test_open_file_success_posix(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """Opens file on POSIX systems."""
        test_file = tmp_path / "test.pdf"
        test_file.touch()

        with patch("os.name", "posix"):
            with patch("sys.platform", "darwin"):
                response = client.post("/open", json={"path": str(test_file)})
                assert response.status_code == 200
                assert response.json()["status"] == "ok"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only test")
    @patch("subprocess.Popen")
    def test_open_reveal_in_finder_darwin(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """Reveals file in Finder with open -R on macOS."""
        test_file = tmp_path / "test.pdf"
        test_file.touch()

        with patch("os.name", "posix"), patch("sys.platform", "darwin"):
            response = client.post("/open", json={"path": str(test_file), "reveal": True})
            assert response.status_code == 200
            mock_popen.assert_called_once_with(["open", "-R", str(test_file)])

    @patch("subprocess.Popen")
    @patch("shutil.which", return_value="/usr/local/bin/code")
    def test_open_code_at_line(
        self, _mock_which: MagicMock, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """Opens source file at specific line in editor when line is provided."""
        code_file = tmp_path / "main.py"
        code_file.write_text("print('hi')\n")

        response = client.post("/open", json={"path": str(code_file), "line": 42})
        assert response.status_code == 200
        mock_popen.assert_called_once_with(["/usr/local/bin/code", "-g", f"{code_file}:42"])

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only test")
    @patch("os.startfile")
    def test_open_file_success_windows(self, mock_startfile: MagicMock, tmp_path: Path) -> None:
        """Opens file on Windows systems."""
        test_file = tmp_path / "test.pdf"
        test_file.touch()

        with patch("os.name", "nt"):
            response = client.post("/open", json={"path": str(test_file)})
            assert response.status_code == 200
            assert response.json()["status"] == "ok"
            mock_startfile.assert_called_once()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only test")
    @patch("os.startfile")
    def test_open_file_success_windows_forward_slashes(
        self, mock_startfile: MagicMock, tmp_path: Path
    ) -> None:
        """Opens file on Windows with forward slash paths."""
        test_file = tmp_path / "test.pdf"
        test_file.touch()

        forward_slash_path = str(test_file).replace("\\", "/")

        with patch("os.name", "nt"):
            response = client.post("/open", json={"path": forward_slash_path})
            assert response.status_code == 200
            assert response.json()["status"] == "ok"
            mock_startfile.assert_called_once()


class TestDocumentsEndpoint:
    """Tests for GET /documents endpoint."""

    def test_documents_database_not_found(self, tmp_path: Path) -> None:
        """Returns empty list when database doesn't exist."""
        db_path = tmp_path / "nonexistent.db"
        response = client.get(f"/documents?db={db_path}")
        assert response.status_code == 200
        data = response.json()
        assert data["documents"] == []
        assert data["stats"]["document_count"] == 0

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_documents_success(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Returns document list on success."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.list_documents.return_value = [{"id": 1, "path": "/doc.pdf", "title": "Test"}]
        mock_store.get_stats.return_value = {
            "document_count": 1,
            "chunk_count": 5,
            "total_size_bytes": 1024,
        }
        mock_store_class.return_value = mock_store

        response = client.get(f"/documents?db={db_path}")
        assert response.status_code == 200
        data = response.json()
        assert len(data["documents"]) == 1
        assert data["stats"]["document_count"] == 1


class TestDeleteDocumentEndpoint:
    """Tests for DELETE /documents/{doc_id} endpoint."""

    def test_delete_database_not_found(self, tmp_path: Path) -> None:
        """Returns 404 when database doesn't exist."""
        db_path = tmp_path / "nonexistent.db"
        response = client.delete(f"/documents/1?db={db_path}")
        assert response.status_code == 404
        assert "Database not found" in response.json()["detail"]

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_delete_document_not_found(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Returns 404 when document doesn't exist."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.delete_document.return_value = False
        mock_store_class.return_value = mock_store

        response = client.delete(f"/documents/999?db={db_path}")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_delete_document_success(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Successfully deletes document."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.delete_document.return_value = True
        mock_store_class.return_value = mock_store

        response = client.delete(f"/documents/1?db={db_path}")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestDeleteDocumentByPathEndpoint:
    """Tests for POST /documents/delete endpoint."""

    def test_delete_no_identifier(self) -> None:
        """Returns 400 when neither doc_id nor path provided."""
        response = client.post("/documents/delete", json={})
        assert response.status_code == 400
        assert "Either doc_id or path" in response.json()["detail"]

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_delete_by_path_success(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Successfully deletes document by path."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.delete_document_by_path.return_value = True
        mock_store_class.return_value = mock_store

        response = client.post(f"/documents/delete?db={db_path}", json={"path": "/path/to/doc.pdf"})
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestCleanupEndpoint:
    """Tests for DELETE /documents/cleanup endpoint."""

    def test_cleanup_database_not_found(self, tmp_path: Path) -> None:
        """Returns 404 when database doesn't exist."""
        from urllib.parse import quote

        db_path = tmp_path / "nonexistent.db"
        # URL encode the path to handle special characters
        encoded_path = quote(str(db_path), safe="")
        response = client.delete(f"/documents/cleanup?db={encoded_path}")
        assert response.status_code == 404
        assert "Database not found" in response.json()["detail"]

    @patch("docfinder.web.app.EmbeddingModel")
    @patch("docfinder.web.app.SQLiteVectorStore")
    def test_cleanup_success(
        self,
        mock_store_class: MagicMock,
        mock_embedder_class: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Successfully removes missing files."""
        from urllib.parse import quote

        db_path = tmp_path / "test.db"
        db_path.touch()

        mock_embedder = MagicMock()
        mock_embedder.dimension = 768
        mock_embedder.model_name = "m"
        mock_embedder_class.return_value = mock_embedder

        mock_store = MagicMock()
        mock_store.get_meta.return_value = None
        mock_store.remove_missing_files.return_value = 2
        mock_store_class.return_value = mock_store

        encoded_path = quote(str(db_path), safe="")
        response = client.delete(f"/documents/cleanup?db={encoded_path}")
        assert response.status_code == 200
        assert response.json()["removed_count"] == 2


class TestIndexEndpoint:
    """Tests for POST /index endpoint."""

    def test_index_no_paths(self) -> None:
        """Returns 400 when no paths provided."""
        response = client.post("/index", json={"paths": []})
        assert response.status_code == 400
        assert "No path provided" in response.json()["detail"]

    def test_index_null_byte_in_path(self) -> None:
        """Returns 400 for path with null byte."""
        response = client.post("/index", json={"paths": ["/path/with\x00null"]})
        assert response.status_code == 400
        assert "null byte" in response.json()["detail"]

    def test_index_path_not_found(self, tmp_path: Path) -> None:
        """Returns error for nonexistent path (403 if outside home, 404 if inside)."""
        # Create path inside home directory that doesn't exist
        fake_path = Path.home() / "docfinder_test_nonexistent_12345"
        response = client.post("/index", json={"paths": [str(fake_path)]})
        # Should be 404 because path is inside home but doesn't exist
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_index_path_not_directory(self, tmp_path: Path) -> None:
        """Returns 400 when path is a file, not directory."""
        # Create file inside home directory
        file_path = Path.home() / "docfinder_test_file_12345.txt"
        file_path.touch()
        try:
            response = client.post("/index", json={"paths": [str(file_path)]})
            assert response.status_code == 400
            assert "must be a directory" in response.json()["detail"]
        finally:
            file_path.unlink()

    def test_index_path_outside_home(self, tmp_path: Path) -> None:
        """Returns 403 for path outside home directory."""
        # Try to access /etc which is definitely outside home
        response = client.post("/index", json={"paths": ["/etc"]})
        assert response.status_code == 403
        assert "outside allowed directory" in response.json()["detail"]

    @patch("docfinder.web.app._run_index_job")
    def test_index_success(
        self, mock_run_index: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Successfully indexes directory."""
        # Create a subdirectory inside home
        test_dir = Path.home() / "DocFinder_test_temp"
        test_dir.mkdir(exist_ok=True)

        try:
            mock_run_index.return_value = {
                "inserted": 1,
                "updated": 0,
                "skipped": 0,
                "failed": 0,
                "processed_files": [],
            }

            with patch("docfinder.web.app._preload_embedder"):
                with TestClient(app) as test_client:
                    response = test_client.post(
                        "/index", json={"paths": [str(test_dir)], "db": str(tmp_path / "test.db")}
                    )
                    if response.status_code == 200:
                        job_id = response.json()["job_id"]
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            job = test_client.get(f"/index/status/{job_id}").json()
                            if job["status"] != "running":
                                assert job["status"] == "complete", job
                                break
                            time.sleep(0.01)
                        else:
                            raise AssertionError(f"Index job {job_id} did not finish")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"
        finally:
            test_dir.rmdir()


class TestFrontendRouter:
    """Tests for the frontend HTML routes."""

    def test_index_page(self) -> None:
        """Returns HTML for index page."""
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "DocFinder" in response.text


class TestLifespanStartup:
    """The app must start without waiting for the embedding model."""

    def test_startup_succeeds_when_embedder_preload_fails(self) -> None:
        """A failing model preload must not prevent the server from starting.

        On a cold cache the bge-m3 download can take longer than the desktop
        app's 30s server-startup timeout; startup must never block on it.
        """
        with patch(
            "docfinder.web.app._get_embedder", side_effect=RuntimeError("model unavailable")
        ):
            with TestClient(app) as test_client:
                response = test_client.get("/system/info")
        assert response.status_code == 200


class TestRagAsk:
    """POST /rag/ask and /rag/ask/stream."""

    def _seed_store(self, tmp_path, privacy=False):
        from docfinder.models import ChunkRecord, DocumentMetadata

        db_path = tmp_path / "ask.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(
            path=Path("/tmp/contratto.pdf"),
            title="Contratto",
            sha256="sha-ask",
            mtime=1.0,
            size=10,
        )
        chunks = [
            ChunkRecord(
                document_path=doc.path,
                index=i,
                text=f"clausola di rinnovo automatico {i}",
                metadata={"title": "Contratto", "page": i + 1},
            )
            for i in range(2)
        ]
        vectors = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]], dtype="float32")
        store.upsert_document(doc, chunks, vectors, privacy=privacy)
        store.close()
        return db_path

    def _fake_embedder(self):
        embedder = MagicMock()
        embedder.dimension = 4
        embedder.embed_query.return_value = np.asarray([1.0, 0.0, 0.0, 0.0])
        return embedder

    def test_rag_ask_returns_sources(self, tmp_path, monkeypatch):
        db_path = self._seed_store(tmp_path)
        fake_llm = MagicMock()
        fake_llm.chat.return_value = "In due casi il rinnovo è annuale [1]."

        monkeypatch.setattr("docfinder.web.app._get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr("docfinder.web.app._get_reranker", lambda: None)
        monkeypatch.setattr("docfinder.web.app._rag_llm", fake_llm)

        resp = client.post(
            "/rag/ask",
            json={"question": "clausole di rinnovo", "db": str(db_path)},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "[1]" in data["answer"]
        assert data["confident"] is True
        assert data["candidates"] >= 1
        sources = data["sources"]
        assert sources and sources[0]["path"] == "/tmp/contratto.pdf"
        assert sources[0]["page"] in (1, 2)
        assert sources[0]["index"] == 1

    def test_rag_ask_privacy_blocks_remote_ollama(self, tmp_path, monkeypatch):
        from docfinder.ollama import OllamaLLM

        db_path = self._seed_store(tmp_path, privacy=True)
        monkeypatch.setattr("docfinder.web.app._get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr("docfinder.web.app._get_reranker", lambda: None)
        monkeypatch.setattr("docfinder.web.app._rag_llm", OllamaLLM("http://10.0.0.5:11434", "m"))

        resp = client.post(
            "/rag/ask",
            json={"question": "clausole di rinnovo", "db": str(db_path)},
        )
        assert resp.status_code == 403

    def test_rag_ask_stream_yields_events(self, tmp_path, monkeypatch):
        db_path = self._seed_store(tmp_path)
        fake_llm = MagicMock()
        fake_llm.chat.return_value = "Risposta citata [1]."

        def _stream(messages, *, max_tokens=1024, temperature=0.2, on_token=None):
            for token in ("Ri", "sposta"):
                on_token(token)
            return "Risposta"

        fake_llm.chat_stream.side_effect = _stream

        monkeypatch.setattr("docfinder.web.app._get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr("docfinder.web.app._get_reranker", lambda: None)
        monkeypatch.setattr("docfinder.web.app._rag_llm", fake_llm)

        resp = client.post(
            "/rag/ask/stream",
            json={"question": "clausole di rinnovo", "db": str(db_path)},
        )
        assert resp.status_code == 200
        events = [
            json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")
        ]
        kinds = [e["type"] for e in events]
        assert kinds[0] == "status"
        assert events[0]["state"] == "searching"
        assert "sources" in kinds
        tokens = [e["text"] for e in events if e["type"] == "token"]
        assert tokens == ["Ri", "sposta"]
        assert kinds[-1] == "done"
        done = events[-1]
        assert done["answer"] == "Risposta"
        assert done["sources"]


class TestPreview:
    """GET /preview/{doc_id}/{chunk_index} and /preview/media/{doc_id}."""

    def _seed(self, tmp_path, path, text, metadata, privacy=False):
        from docfinder.models import ChunkRecord, DocumentMetadata

        db_path = tmp_path / "preview.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(
            path=Path(path), title=path, sha256=f"sha-{path}", mtime=1.0, size=10
        )
        chunks = [ChunkRecord(document_path=doc.path, index=0, text=text, metadata=metadata)]
        store.upsert_document(doc, chunks, np.zeros((1, 4), dtype="float32"), privacy=privacy)
        doc_id = store.connection.execute("SELECT id FROM documents").fetchone()["id"]
        store.close()
        return db_path, doc_id

    def test_preview_pdf_returns_page_image_and_highlights(self, tmp_path):
        import fitz

        pdf_path = tmp_path / "contratto.pdf"
        doc = fitz.open()
        doc.new_page()  # page 1 (empty)
        page2 = doc.new_page()
        page2.insert_text((72, 96), "Il contratto si rinnova automaticamente per 12 mesi")
        doc.save(str(pdf_path))
        doc.close()

        db_path, doc_id = self._seed(
            tmp_path,
            str(pdf_path),
            "Il contratto si rinnova automaticamente per 12 mesi",
            {"title": "contratto.pdf", "page": 2},
        )

        resp = client.get(f"/preview/{doc_id}/0", params={"db": str(db_path)})
        assert resp.status_code == 200
        data = resp.json()
        assert data["kind"] == "pdf"
        assert data["page"] == 2
        assert data["total_pages"] == 2
        assert data["image"].startswith("data:image/png")
        assert data["highlights"], "expected highlight rects for the chunk text"

    def test_preview_text_returns_line_window(self, tmp_path):
        py_path = tmp_path / "script.py"
        lines = [f"line {i}" for i in range(1, 31)]
        py_path.write_text("\n".join(lines), encoding="utf-8")

        db_path, doc_id = self._seed(
            tmp_path,
            str(py_path),
            "line 11",
            {"title": "script.py", "line_start": 11, "line_end": 11},
        )

        resp = client.get(f"/preview/{doc_id}/0", params={"db": str(db_path)})
        assert resp.status_code == 200
        data = resp.json()
        assert data["kind"] == "text"
        assert data["lines"]["start"] <= 11 <= data["lines"]["end"]
        assert "line 11" in data["text"]

    def test_preview_unknown_document_404(self, tmp_path):
        db_path, _ = self._seed(tmp_path, "/tmp/x.txt", "x", {"title": "x"})
        resp = client.get("/preview/999/0", params={"db": str(db_path)})
        assert resp.status_code == 404

    def test_preview_media_refuses_missing_file_404(self, tmp_path):
        db_path, doc_id = self._seed(tmp_path, "/tmp/gone.pdf", "x", {"title": "gone"})
        resp = client.get(f"/preview/media/{doc_id}", params={"db": str(db_path)})
        assert resp.status_code == 404

    def test_preview_media_serves_existing_file(self, tmp_path):
        txt_path = tmp_path / "real.txt"
        txt_path.write_text("ciao", encoding="utf-8")
        db_path, doc_id = self._seed(tmp_path, str(txt_path), "ciao", {"title": "real"})
        resp = client.get(f"/preview/media/{doc_id}", params={"db": str(db_path)})
        assert resp.status_code == 200
        assert b"ciao" in resp.content


class TestSync:
    """Watched-folder settings and the sync endpoints (isolated settings file)."""

    @pytest.fixture(autouse=True)
    def _isolated_settings(self, tmp_path, monkeypatch):
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr("docfinder.settings.get_settings_path", lambda: settings_file)
        from docfinder.web import app as webapp

        fake_embedder = MagicMock()
        fake_embedder.dimension = 4
        fake_embedder.embed_query.return_value = np.zeros(4)
        fake_embedder.embed.return_value = np.zeros((1, 4))
        monkeypatch.setattr(webapp, "_get_embedder", lambda: fake_embedder)
        monkeypatch.setattr(webapp, "_resolve_db_path", lambda db: tmp_path / "sync.db")
        yield webapp
        webapp._stop_sync()

    def test_sync_folders_add_remove_roundtrip(self, tmp_path):
        import shutil
        import uuid

        from docfinder.settings import load_settings

        folder = Path.home() / "Library" / "Caches" / f"docfinder-sync-test-{uuid.uuid4().hex[:8]}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            resp = client.post("/sync/folders", json={"add": [str(folder)]})
            assert resp.status_code == 200
            assert resp.json()["watched_folders"] == [str(folder)]
            assert str(folder) in load_settings()["watched_folders"]

            resp = client.get("/sync/status")
            assert resp.status_code == 200
            assert resp.json()["watched_folders"] == [str(folder)]

            resp = client.post("/sync/folders", json={"remove": [str(folder)]})
            assert resp.status_code == 200
            assert resp.json()["watched_folders"] == []
            assert load_settings()["watched_folders"] == []
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_sync_folders_rejects_outside_home(self):
        resp = client.post("/sync/folders", json={"add": ["/etc"]})
        assert resp.status_code == 403

    def test_sync_reconcile_without_folders(self):
        resp = client.post("/sync/reconcile")
        assert resp.status_code == 200
        assert resp.json() == {"events": 0}

    def test_embed_lock_serializes_jobs(self, tmp_path, monkeypatch):
        from docfinder.index.watcher import WatchEvent
        from docfinder.web import app as webapp

        sync_queue = webapp.IndexJobQueue(webapp._sync_runner)
        sync_queue.start()
        webapp._sync_state["queue"] = sync_queue
        try:
            webapp._EMBED_LOCK.acquire()
            try:
                sync_queue.submit(WatchEvent(path=str(tmp_path / "missing.txt"), kind="created"))
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline and sync_queue.pending == 0:
                    time.sleep(0.02)
                # The job is parked: the runner cannot take the lock we hold.
                assert sync_queue.pending == 1
            finally:
                webapp._EMBED_LOCK.release()

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and sync_queue.pending > 0:
                time.sleep(0.02)
            assert sync_queue.pending == 0
        finally:
            sync_queue.stop(join=True)


class TestOrganizationRoutes:
    """Collections, favorites and saved searches endpoints."""

    def _seed_doc(self, tmp_path, path, text=" contenuto "):
        from docfinder.models import ChunkRecord, DocumentMetadata

        db_path = tmp_path / "org.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(
            path=Path(path), title=Path(path).name, sha256=f"sha{path}", mtime=1.0, size=10
        )
        chunks = [
            ChunkRecord(document_path=doc.path, index=0, text=text, metadata={"title": doc.title})
        ]
        store.upsert_document(doc, chunks, np.zeros((1, 4), dtype="float32"))
        store.close()
        return db_path

    def test_collections_flow(self, tmp_path):
        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        doc_id = 1

        resp = client.post("/collections", json={"name": "Contratti", "db": str(db_path)})
        assert resp.status_code == 200
        cid = resp.json()["id"]

        resp = client.get("/collections", params={"db": str(db_path)})
        assert resp.status_code == 200
        assert resp.json()["collections"][0]["name"] == "Contratti"

        resp = client.post(
            f"/collections/{cid}/documents", json={"document_ids": [doc_id], "db": str(db_path)}
        )
        assert resp.status_code == 200

        resp = client.get("/collections", params={"db": str(db_path)})
        assert resp.json()["collections"][0]["document_count"] == 1

        resp = client.patch(
            f"/collections/{cid}", json={"name": "Contratti 2026", "db": str(db_path)}
        )
        assert resp.status_code == 200

        resp = client.delete(f"/collections/{cid}", params={"db": str(db_path)})
        assert resp.status_code == 200
        assert client.get("/documents", params={"db": str(db_path)}).status_code == 200

    def test_collections_duplicate_name_409(self, tmp_path):
        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        client.post("/collections", json={"name": "Dup", "db": str(db_path)})
        resp = client.post("/collections", json={"name": "Dup", "db": str(db_path)})
        assert resp.status_code == 409

    def test_favorite_toggle_exposed_in_documents(self, tmp_path):
        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        resp = client.post("/documents/1/favorite", json={"favorite": True, "db": str(db_path)})
        assert resp.status_code == 200
        docs = client.get("/documents", params={"db": str(db_path)}).json()
        first = docs["documents"][0] if isinstance(docs, dict) else docs[0]
        assert first["favorite"] is True

    def test_saved_searches_crud(self, tmp_path):
        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        resp = client.post(
            "/saved-searches",
            json={"name": "Rinnovi", "query": "rinnovo", "folders": ["/tmp"], "db": str(db_path)},
        )
        assert resp.status_code == 200
        sid = resp.json()["id"]

        resp = client.get("/saved-searches", params={"db": str(db_path)})
        assert resp.json()["searches"][0]["name"] == "Rinnovi"
        assert resp.json()["searches"][0]["folders"] == ["/tmp"]

        assert (
            client.delete(f"/saved-searches/{sid}", params={"db": str(db_path)}).status_code == 200
        )
        assert client.get("/saved-searches", params={"db": str(db_path)}).json()["searches"] == []


class TestNotesRoutes:
    """Post-it notes: CRUD with embeddings, AI draft generation."""

    def _seed_doc(self, tmp_path, path, privacy=False):
        from docfinder.models import ChunkRecord, DocumentMetadata

        db_path = tmp_path / "notes.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(
            path=Path(path), title=Path(path).name, sha256=f"sha{path}", mtime=1.0, size=10
        )
        chunks = [
            ChunkRecord(
                document_path=doc.path,
                index=0,
                text="clausola di rinnovo automatico",
                metadata={"title": doc.title, "page": 1},
            )
        ]
        store.upsert_document(doc, chunks, np.zeros((1, 4), dtype="float32"), privacy=privacy)
        store.close()
        return db_path

    def _fake_embedder(self):
        embedder = MagicMock()
        embedder.dimension = 4
        embedder.embed_query.return_value = np.zeros(4)
        embedder.embed.return_value = np.zeros((1, 4))
        return embedder

    def test_notes_crud_with_embedding(self, tmp_path, monkeypatch):
        from docfinder.web import app as webapp

        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        monkeypatch.setattr(webapp, "_get_embedder", lambda: self._fake_embedder())

        resp = client.post(
            "/documents/1/notes",
            json={"text": "Importante per Acme", "db": str(db_path)},
        )
        assert resp.status_code == 200
        note_id = resp.json()["id"]

        resp = client.get("/documents/1/notes", params={"db": str(db_path)})
        notes = resp.json()["notes"]
        assert notes[0]["id"] == note_id
        assert notes[0]["text"] == "Importante per Acme"

        resp = client.patch(
            f"/notes/{note_id}", json={"text": "Importante: rinnovo 60gg", "db": str(db_path)}
        )
        assert resp.status_code == 200
        assert (
            client.get("/documents/1/notes", params={"db": str(db_path)}).json()["notes"][0]["text"]
            == "Importante: rinnovo 60gg"
        )

        assert client.delete(f"/notes/{note_id}", params={"db": str(db_path)}).status_code == 200
        assert client.get("/documents/1/notes", params={"db": str(db_path)}).json()["notes"] == []

    def test_notes_generate_returns_draft(self, tmp_path, monkeypatch):
        from docfinder.web import app as webapp

        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf")
        monkeypatch.setattr(webapp, "_get_embedder", lambda: self._fake_embedder())
        fake_llm = MagicMock()
        fake_llm.n_ctx = 4096
        fake_llm.chat.return_value = "Contratto con rinnovo automatico annuale."
        monkeypatch.setattr(webapp, "_rag_llm", fake_llm)

        resp = client.post(
            "/notes/generate",
            json={"document_id": 1, "prompt": "Perché è importante?", "db": str(db_path)},
        )
        assert resp.status_code == 200
        assert "rinnovo" in resp.json()["draft"].lower()

    def test_notes_generate_privacy_blocks_remote_ollama(self, tmp_path, monkeypatch):
        from docfinder.ollama import OllamaLLM
        from docfinder.web import app as webapp

        db_path = self._seed_doc(tmp_path, "/tmp/a.pdf", privacy=True)
        monkeypatch.setattr(webapp, "_get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr(webapp, "_rag_llm", OllamaLLM("http://10.0.0.5:11434", "m"))

        resp = client.post(
            "/notes/generate",
            json={"document_id": 1, "prompt": "Perché è importante?", "db": str(db_path)},
        )
        assert resp.status_code == 403


class TestPrivacyScopeRegression:
    """Reviewer findings C2/C3: privacy guard must respect normalized scopes."""

    def _seed(self, tmp_path, subdir="docs", privacy=True, favorite=False, note=False):
        from docfinder.models import ChunkRecord, DocumentMetadata

        folder = tmp_path / subdir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "privato.pdf"
        path.write_bytes(b"%PDF-1.4")

        db_path = tmp_path / "scope.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(path=path, title="privato", sha256="sp", mtime=1.0, size=8)
        chunks = [
            ChunkRecord(
                document_path=path,
                index=0,
                text="contenuto riservato",
                metadata={"title": "privato", "page": 1},
            )
        ]
        store.upsert_document(
            doc, chunks, np.asarray([[1, 0, 0, 0]], dtype="float32"), privacy=privacy
        )
        doc_id = store.connection.execute("SELECT id FROM documents").fetchone()["id"]
        store.set_favorite(doc_id, favorite)
        if note:
            import sqlite3 as _sq

            store.add_note(
                doc_id,
                "nota riservata sul documento privato",
                embedding=_sq.Binary(np.asarray([1, 0, 0, 0], dtype="float32").tobytes()),
            )
        store.close()
        return db_path, folder

    def _fake_embedder(self):
        embedder = MagicMock()
        embedder.dimension = 4
        embedder.embed_query.return_value = np.asarray([1.0, 0, 0, 0])
        return embedder

    def test_trailing_slash_folder_still_blocks_remote_llm(self, tmp_path, monkeypatch):
        from docfinder.ollama import OllamaLLM

        db_path, folder = self._seed(tmp_path)
        monkeypatch.setattr("docfinder.web.app._get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr("docfinder.web.app._get_reranker", lambda: None)
        monkeypatch.setattr("docfinder.web.app._rag_llm", OllamaLLM("http://10.0.0.5:11434", "m"))

        resp = client.post(
            "/rag/ask",
            json={
                "question": "contenuto riservato",
                "db": str(db_path),
                "folders": [str(folder) + "/"],
            },
        )
        assert resp.status_code == 403

    def test_out_of_scope_privacy_note_not_used_with_remote_llm(self, tmp_path, monkeypatch):
        from docfinder.ollama import OllamaLLM

        db_path, _ = self._seed(tmp_path, privacy=True, favorite=False, note=True)
        fake_llm = MagicMock()
        fake_llm.chat.return_value = "senza fonti [1]"
        monkeypatch.setattr("docfinder.web.app._get_embedder", lambda: self._fake_embedder())
        monkeypatch.setattr("docfinder.web.app._get_reranker", lambda: None)
        monkeypatch.setattr("docfinder.web.app._rag_llm", OllamaLLM("http://10.0.0.5:11434", "m"))

        resp = client.post(
            "/rag/ask",
            json={"question": "nota", "db": str(db_path), "favorite": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert all(s["path"] != str(tmp_path / "docs" / "privato.pdf") for s in data["sources"])
        sent = str(fake_llm.chat.call_args)
        assert "nota riservata" not in sent


class TestRebuildUserData:
    """Reviewer finding C4: rebuilding the index must remap notes/collections."""

    def test_snapshot_and_restore_user_data_by_path(self, tmp_path):
        from docfinder.web.app import _restore_user_data, _snapshot_user_data

        db_path = tmp_path / "live.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        from docfinder.models import ChunkRecord, DocumentMetadata

        for name in ("alpha", "beta"):
            path = tmp_path / f"{name}.pdf"
            doc = DocumentMetadata(path=path, title=name, sha256=name, mtime=1.0, size=1)
            chunks = [ChunkRecord(document_path=path, index=0, text=name, metadata={"title": name})]
            doc_id, _ = store.init_document(doc)
            store.insert_chunks(doc_id, chunks, np.zeros((1, 4), dtype="float32"))
        beta_id = store.connection.execute(
            "SELECT id FROM documents WHERE path LIKE '%beta.pdf'"
        ).fetchone()["id"]
        store.add_note(beta_id, "nota su beta", source="manual")
        store.set_favorite(beta_id, True)
        cid = store.add_collection("Contratti")
        store.set_document_collections(beta_id, [cid])
        store.close()

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            snapshot = _snapshot_user_data(conn)
            # Simulate the rebuild: same paths, reversed ids.
            conn.execute("DELETE FROM document_notes")
            conn.execute("DELETE FROM document_collections")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            alpha_path = str(tmp_path / "alpha.pdf")
            beta_path = str(tmp_path / "beta.pdf")
            conn.execute(
                "INSERT INTO documents(id,path,title,sha256,mtime,size,privacy) VALUES (1,?,?,?,1,1,0)",
                (beta_path, "beta", "beta"),
            )
            conn.execute(
                "INSERT INTO documents(id,path,title,sha256,mtime,size,privacy) VALUES (2,?,?,?,1,1,0)",
                (alpha_path, "alpha", "alpha"),
            )
            _restore_user_data(conn, snapshot, embedder=None)
            conn.commit()

            note = conn.execute(
                "SELECT n.text, d.path FROM document_notes n JOIN documents d ON d.id=n.document_id"
            ).fetchone()
            assert note["path"] == beta_path
            assert note["text"] == "nota su beta"
            mem = conn.execute(
                "SELECT d.path FROM document_collections dc JOIN documents d ON d.id=dc.document_id"
            ).fetchone()
            assert mem["path"] == beta_path
            fav = conn.execute(
                "SELECT favorite FROM documents WHERE path = ?", (beta_path,)
            ).fetchone()
            assert fav["favorite"] == 1
        finally:
            conn.close()


class TestDocumentsPayloadV3:
    def test_documents_include_collections_notes_and_favorite(self, tmp_path):
        from docfinder.models import ChunkRecord, DocumentMetadata

        db_path = tmp_path / "docs.db"
        store = SQLiteVectorStore(db_path, dimension=4)
        doc = DocumentMetadata(path=tmp_path / "a.pdf", title="A", sha256="sa", mtime=1.0, size=1)
        chunks = [ChunkRecord(document_path=doc.path, index=0, text="x", metadata={"title": "A"})]
        store.upsert_document(doc, chunks, np.zeros((1, 4), dtype="float32"))
        doc_id = store.connection.execute("SELECT id FROM documents").fetchone()["id"]
        cid = store.add_collection("Contratti")
        with store.transaction():
            store.set_document_collections(doc_id, [cid])
            store.set_favorite(doc_id, True)
            store.add_note(doc_id, "nota", embedding=b"\x00" * 16)
        store.close()

        resp = client.get("/documents", params={"db": str(db_path)})
        assert resp.status_code == 200
        documents = resp.json()["documents"]
        assert documents[0]["favorite"] is True
        assert documents[0]["note_count"] == 1
        assert [c["name"] for c in documents[0]["collections"]] == ["Contratti"]
