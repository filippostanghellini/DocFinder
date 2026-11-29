"""Tests for the local server clients (Ollama embeddings, OpenAI-compatible chat)."""

from __future__ import annotations

import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from docfinder.ollama import (
    OllamaEmbedder,
    OllamaError,
    OpenAICompatLLM,
    _l2_normalize,
    _request,
    list_server_models,
    openai_base_url,
)


def _fake_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


class TestRequest:
    """Tests for the urllib request helper."""

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_get_parses_json(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.return_value = _fake_response({"models": []})
        data = _request("http://localhost:11434", "/api/tags", timeout=5)
        assert data == {"models": []}

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_post_sends_payload(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.return_value = _fake_response({"ok": True})
        _request("http://localhost:11434/", "/api/chat", {"model": "x"})
        req = mock_urlopen.call_args[0][0]
        assert json.loads(req.data.decode()) == {"model": "x"}

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_no_authorization_header(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.return_value = _fake_response({})
        _request("http://x", "/api/tags")
        req = mock_urlopen.call_args[0][0]
        assert req.get_header("Authorization") is None

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_http_error_raises_server_error(self, mock_urlopen: MagicMock) -> None:
        err = urllib.error.HTTPError(
            "http://x", 404, "Not Found", {}, io.BytesIO(json.dumps({"error": "nope"}).encode())
        )
        mock_urlopen.side_effect = err
        with pytest.raises(OllamaError, match="HTTP 404"):
            _request("http://x", "/api/tags")

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_url_error_raises_unreachable(self, mock_urlopen: MagicMock) -> None:
        mock_urlopen.side_effect = urllib.error.URLError("refused")
        with pytest.raises(OllamaError, match="unreachable"):
            _request("http://x", "/api/tags")

    @patch("docfinder.ollama.urllib.request.urlopen")
    def test_bad_json_raises_server_error(self, mock_urlopen: MagicMock) -> None:
        resp = MagicMock()
        resp.read.return_value = b"not json"
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = resp
        with pytest.raises(OllamaError, match="Invalid response"):
            _request("http://x", "/api/tags")


class TestOpenAIBaseUrl:
    def test_appends_v1(self) -> None:
        assert openai_base_url("http://127.0.0.1:1234") == "http://127.0.0.1:1234/v1"

    def test_keeps_v1(self) -> None:
        assert openai_base_url("http://127.0.0.1:1234/v1/") == "http://127.0.0.1:1234/v1"


class TestListModels:
    @patch("docfinder.ollama._request")
    def test_returns_model_ids(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {
            "data": [{"id": "llama3"}, {"id": "nomic-embed-text"}, {"object": "x"}]
        }
        models = list_server_models("http://x")
        assert models == [
            {"name": "llama3", "size_bytes": None},
            {"name": "nomic-embed-text", "size_bytes": None},
        ]
        assert mock_request.call_args[0][:2] == ("http://x/v1", "/models")


class TestL2Normalize:
    def test_normalizes_rows(self) -> None:
        vectors = np.array([[3.0, 0.0], [0.0, 2.0]], dtype="float32")
        out = _l2_normalize(vectors)
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)

    def test_zero_row_safe(self) -> None:
        vectors = np.array([[0.0, 0.0]], dtype="float32")
        assert np.allclose(_l2_normalize(vectors), 0.0)


class TestOllamaEmbedder:
    @patch("docfinder.ollama._request")
    def test_embed_returns_normalized_float32(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"embeddings": [[1.0, 2.0], [3.0, 4.0]]}
        embedder = OllamaEmbedder("http://x", "m")
        out = embedder.embed(["a", "b"])
        assert out.dtype == np.float32
        assert out.shape == (2, 2)
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)

    @patch("docfinder.ollama._request")
    def test_invalid_response_raises(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"embeddings": []}
        with pytest.raises(OllamaError, match="no/invalid"):
            OllamaEmbedder("http://x", "m").embed(["a"])

    @patch("docfinder.ollama._request")
    def test_dimension_probed_and_memoized(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"embeddings": [[1.0, 2.0, 3.0]]}
        embedder = OllamaEmbedder("http://x", "m")
        assert embedder.dimension == 3
        assert embedder.dimension == 3
        assert mock_request.call_count == 1

    @patch("docfinder.ollama._request")
    def test_embed_query_single_vector(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"embeddings": [[1.0, 2.0]]}
        out = OllamaEmbedder("http://x", "m").embed_query("q")
        assert out.shape == (2,)


class TestOpenAICompatLLM:
    @patch("docfinder.ollama._request")
    def test_chat_returns_content(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"choices": [{"message": {"content": " hello "}}]}
        answer = OpenAICompatLLM("http://x", "m").chat([{"role": "user", "content": "hi"}])
        assert answer == "hello"

    @patch("docfinder.ollama._request")
    def test_chat_maps_options(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {"choices": [{"message": {"content": ""}}]}
        OpenAICompatLLM("http://x", "m").chat(
            [{"role": "user", "content": "hi"}], max_tokens=64, temperature=0.5
        )
        base, path, payload = mock_request.call_args[0]
        assert (base, path) == ("http://x/v1", "/chat/completions")
        assert payload["max_tokens"] == 64
        assert payload["temperature"] == 0.5
        assert payload["stream"] is False

    @patch("docfinder.ollama._request")
    def test_chat_missing_choices(self, mock_request: MagicMock) -> None:
        mock_request.return_value = {}
        assert OpenAICompatLLM("http://x", "m").chat([{"role": "user", "content": "hi"}]) == ""


class TestChatStream:
    """Token streaming over /v1/chat/completions."""

    @patch("docfinder.ollama._sse_request", create=True)
    def test_chat_stream_parses_deltas(self, mock_stream: MagicMock) -> None:
        chunks = [
            {"choices": [{"delta": {"content": "ci"}}]},
            {"choices": [{"delta": {"content": "ao"}}]},
        ]
        mock_stream.return_value = iter(chunks)

        llm = OpenAICompatLLM("http://localhost:1234", "qwen")
        tokens: list[str] = []
        text = llm.chat_stream(
            [{"role": "user", "content": "ciao"}],
            on_token=tokens.append,
        )

        assert tokens == ["ci", "ao"]
        assert text == "ciao"
        base, path, payload = mock_stream.call_args[0]
        assert (base, path) == ("http://localhost:1234/v1", "/chat/completions")
        assert payload["stream"] is True


class TestIsLocalUrl:
    def test_localhost_variants(self) -> None:
        from docfinder.ollama import is_local_url

        assert is_local_url("http://127.0.0.1:11434")
        assert is_local_url("http://localhost:11434")
        assert is_local_url("http://LOCALHOST:11434")
        assert is_local_url("https://[::1]:11434")

    def test_remote(self) -> None:
        from docfinder.ollama import is_local_url

        assert not is_local_url("http://vps.example.com:11434")
        assert not is_local_url("http://8.8.8.8:11434")

    def test_garbage(self) -> None:
        from docfinder.ollama import is_local_url

        assert is_local_url("not a url") is False  # urlsplit("") → no hostname
        assert is_local_url("") is False
