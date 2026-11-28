"""Local server clients: Ollama embeddings and OpenAI-compatible chat."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np


class OllamaError(Exception):
    """Raised when a local server cannot be reached or returns an error."""


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}


def is_local_url(url: str) -> bool:
    """Return True if the URL points at this machine (no data leaves it)."""
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    return host.lower() in _LOCAL_HOSTS


def openai_base_url(base_url: str) -> str:
    """Return the OpenAI-compatible root, accepting URLs with or without /v1."""
    base = base_url.rstrip("/")
    return base if base.endswith("/v1") else base + "/v1"


def _request(base_url: str, path: str, payload: dict | None = None, *, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode()).get("error", str(exc))
        except Exception:
            detail = str(exc)
        raise OllamaError(f"Server HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaError(f"Server unreachable at {base_url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise OllamaError(f"Invalid response from server: {exc}") from exc


def _sse_request(base_url: str, path: str, payload: dict, *, timeout: int = 300):
    """Yield parsed events from an OpenAI-compatible server-sent-events stream."""
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    yield json.loads(chunk)
                except json.JSONDecodeError:
                    continue
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode()).get("error", str(exc))
        except Exception:
            detail = str(exc)
        raise OllamaError(f"Server HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaError(f"Server unreachable at {base_url}: {exc}") from exc


def list_server_models(base_url: str, *, timeout: int = 5) -> list[dict]:
    """Return models on an OpenAI-compatible server: [{"name", "size_bytes"}]."""
    data = _request(openai_base_url(base_url), "/models", timeout=timeout)
    return [
        {"name": m["id"], "size_bytes": None}
        for m in data.get("data", [])
        if isinstance(m, dict) and m.get("id")
    ]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class OllamaEmbedder:
    """Drop-in for EmbeddingModel backed by an Ollama server (duck-typed)."""

    def __init__(self, base_url: str, model_name: str, *, timeout: int = 120):
        self.base_url = base_url
        self.model_name = model_name
        self.backend = "ollama"
        self.config = SimpleNamespace(model_name=model_name, backend="ollama", device=None)
        self._timeout = timeout
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            vectors = self.ollama_embed(["dimension probe"])
            self._dimension = int(vectors.shape[1])
        return self._dimension

    def ollama_embed(self, texts: list[str]) -> np.ndarray:
        data = _request(
            self.base_url,
            "/api/embed",
            {"model": self.model_name, "input": list(texts)},
            timeout=self._timeout,
        )
        vectors = data.get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise OllamaError(f"Ollama returned no/invalid embeddings for {self.model_name}")
        return _l2_normalize(np.asarray(vectors, dtype="float32"))

    def embed(self, texts, *, batch_size=None) -> np.ndarray:
        return self.ollama_embed(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self.ollama_embed([text])[0]


class OpenAICompatLLM:
    """Drop-in for LocalLLM backed by an OpenAI-compatible chat endpoint."""

    n_ctx = 8192  # ponytail: constant context budget; query the server if precision ever matters

    def __init__(self, base_url: str, model_name: str, *, timeout: int = 300):
        self.base_url = base_url
        self._api_base = openai_base_url(base_url)
        self.model_name = model_name
        self._timeout = timeout

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        data = _request(
            self._api_base,
            "/chat/completions",
            {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=self._timeout,
        )
        choices = data.get("choices") or [{}]
        return str(((choices[0].get("message") or {}).get("content") or "")).strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        on_token=None,
    ) -> str:
        """Stream chat completions: ``on_token`` per delta, returns full text."""
        parts: list[str] = []
        for chunk in _sse_request(
            self._api_base,
            "/chat/completions",
            {
                "model": self.model_name,
                "messages": messages,
                "stream": True,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=self._timeout,
        ):
            choices = chunk.get("choices") or [{}]
            token = (choices[0].get("delta") or {}).get("content")
            if token:
                parts.append(token)
                if on_token:
                    on_token(token)
        return "".join(parts).strip()
