"""RAG engine - coordinates semantic search with local LLM generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from docfinder.index.search import Searcher, SearchResult
from docfinder.index.storage import SQLiteVectorStore
from docfinder.rag.llm import LocalLLM, ModelSpec, ensure_model, select_model

logger = logging.getLogger(__name__)

# Rough token budget.  1 token ≈ 4 chars for English text.
_MAX_CONTEXT_TOKENS = 4000
_CHARS_PER_TOKEN = 4
_MAX_CONTEXT_CHARS = _MAX_CONTEXT_TOKENS * _CHARS_PER_TOKEN  # 16 000 chars

# Documents with at most this many chunks are loaded in full (entire doc as context).
# 20 chunks × ~500 chars ≈ 10 000 chars, well within the 16 000 char budget.
_SMALL_DOC_THRESHOLD = 20

# Below this rerank score the engine answers honestly instead of hallucinating.
_CONFIDENCE_THRESHOLD = 0.30

# Per-document context budget for the cited-answer pipeline.
_ANSWER_DOC_CONTEXT_CHARS = 2800

_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided document context. "
    "Use ONLY the information from the context below to answer. "
    "If the context does not contain enough information, say so clearly. "
    "Answer in the same language as the user's question."
)

_ANSWER_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using the numbered context passages "
    "provided by the user. Use ONLY those passages. Cite the passages you used with their "
    "number in square brackets, like [1] or [2]. If the passages do not contain enough "
    "information, say so clearly. Answer in the same language as the user's question."
)


@dataclass(slots=True)
class RAGResult:
    """Result produced by the RAG pipeline."""

    answer: str
    sources: List[SearchResult]
    context_chunks: List[dict]


@dataclass(slots=True)
class Citation:
    """One numbered source of a cited answer."""

    index: int
    document_id: int
    path: str
    title: str
    chunk_index: int = 0
    page: int | None = None
    line_start: int | None = None
    start_sec: float | None = None
    snippet: str = ""
    kind: str = "chunk"
    note_id: int | None = None


@dataclass(slots=True)
class RAGAnswer:
    """Cited answer produced by the cross-library pipeline."""

    answer: str
    sources: List[Citation] = field(default_factory=list)
    candidates: int = 0
    passages: int = 0
    confident: bool = True


_NO_RESULTS_ANSWER = (
    "Non ho trovato documenti pertinenti per la tua domanda nella libreria indicizzata."
)
_LOW_CONFIDENCE_ANSWER = (
    "Non ho trovato passaggi abbastanza pertinenti per rispondere. "
    "Ecco i più vicini: puoi aprirli o provare a riformulare la domanda."
)


@dataclass(slots=True)
class PreparedAnswer:
    """Search + citation phase of answer(), ready for generation."""

    question: str
    contexts: list[tuple[Citation, str]] = field(default_factory=list)
    candidates: int = 0
    confident: bool = True
    no_results: bool = False


class RAGEngine:
    """Orchestrates retrieval (Searcher) and generation (LocalLLM).

    Usage::

        engine = RAGEngine.from_defaults(db_path, embedder)
        result = engine.query("What is the main finding?")
    """

    def __init__(
        self,
        searcher: Searcher,
        store: SQLiteVectorStore,
        llm: LocalLLM,
        *,
        window_size: int = 10,
    ) -> None:
        self.searcher = searcher
        self.store = store
        self.llm = llm
        self.window_size = window_size

    @classmethod
    def from_defaults(
        cls,
        db_path: Path,
        embedder: "docfinder.embedding.encoder.EmbeddingModel",  # noqa: F821
        *,
        model_spec: ModelSpec | None = None,
        models_dir: Path | None = None,
        window_size: int = 10,
        n_ctx: int | None = None,
    ) -> "RAGEngine":
        """Convenience constructor that wires everything together.

        * Auto-selects the best GGUF model for the current machine.
        * Downloads the model if not cached.
        * Opens the SQLite store and creates a Searcher.
        """
        store = SQLiteVectorStore(db_path, dimension=embedder.dimension)
        searcher = Searcher(embedder, store)

        if model_spec is None:
            model_spec = select_model()
        if n_ctx is None:
            n_ctx = model_spec.ctx_size
        model_path = ensure_model(model_spec, models_dir)
        llm = LocalLLM(model_path, n_ctx=n_ctx)

        return cls(searcher, store, llm, window_size=window_size)

    # ── public API ──────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        *,
        top_k: int = 3,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> RAGResult:
        """Run the full RAG pipeline: search → build context → generate answer."""
        results = self.searcher.search(question, top_k=top_k)
        if not results:
            return RAGResult(
                answer="No relevant documents found for your query.",
                sources=[],
                context_chunks=[],
            )

        context_chunks = self._build_context(results)
        context_text = self._assemble_context_text(context_chunks, results)
        answer = self._generate(
            question, context_text, max_tokens=max_tokens, temperature=temperature
        )

        return RAGResult(answer=answer, sources=results, context_chunks=context_chunks)

    # ── cited cross-library answer ──────────────────────────────────────

    def answer(
        self,
        question: str,
        *,
        top_k: int = 8,
        max_per_doc: int = 2,
        folders: list[str] | None = None,
        collection_ids: list[int] | None = None,
        favorite: bool | None = None,
        include_notes: bool = True,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> RAGAnswer:
        """Answer one question across the library, citing numbered passages."""
        prepared = self.prepare(
            question,
            top_k=top_k,
            max_per_doc=max_per_doc,
            folders=folders,
            collection_ids=collection_ids,
            favorite=favorite,
            include_notes=include_notes,
        )
        answer = self.generate(prepared, max_tokens=max_tokens, temperature=temperature)
        return RAGAnswer(
            answer=answer,
            sources=[citation for citation, _ in prepared.contexts],
            candidates=prepared.candidates,
            passages=len(prepared.contexts),
            confident=prepared.confident,
        )

    def prepare(
        self,
        question: str,
        *,
        top_k: int = 8,
        max_per_doc: int = 2,
        folders: list[str] | None = None,
        collection_ids: list[int] | None = None,
        favorite: bool | None = None,
        include_notes: bool = True,
    ) -> PreparedAnswer:
        """Run retrieval, diversity and context expansion; no LLM call."""
        results = self.searcher.search(
            question,
            top_k=top_k,
            folders=folders,
            collection_ids=collection_ids,
            favorite=favorite,
            include_notes=include_notes,
        )
        candidates = len(results)
        if not results:
            return PreparedAnswer(question=question, candidates=0, confident=False, no_results=True)

        # Diversity: at most ``max_per_doc`` passages per document.
        per_doc: dict[str, int] = {}
        selected: List[SearchResult] = []
        for result in results:
            key = str(result.path)
            if per_doc.get(key, 0) >= max_per_doc:
                continue
            per_doc[key] = per_doc.get(key, 0) + 1
            selected.append(result)

        contexts: list[tuple[Citation, str]] = []
        for index, result in enumerate(selected, start=1):
            citation, text = self._expand_for_answer(result, index)
            if text:
                contexts.append((citation, text))

        best_score = max(result.score for result in results)
        confident = best_score >= _CONFIDENCE_THRESHOLD
        return PreparedAnswer(
            question=question,
            contexts=contexts,
            candidates=candidates,
            confident=confident,
        )

    def generate(
        self,
        prepared: PreparedAnswer,
        *,
        stream: bool = False,
        on_token=None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        """Generate the answer for a prepared context; optional token streaming."""
        if prepared.no_results:
            return _NO_RESULTS_ANSWER
        if not prepared.confident:
            return _LOW_CONFIDENCE_ANSWER

        context_text = self._numbered_context_text(prepared.contexts)
        messages = [
            {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text}\n\n"
                    f"Question: {prepared.question}\n\n"
                    "Answer based only on the context above and cite the passages "
                    "you used with [n]:"
                ),
            },
        ]
        if stream and on_token is not None:
            raw = self.llm.chat_stream(
                messages, max_tokens=max_tokens, temperature=temperature, on_token=on_token
            )
        else:
            raw = self.llm.chat(messages, max_tokens=max_tokens, temperature=temperature)
        return self._strip_invalid_citations(raw, len(prepared.contexts))

    def _expand_for_answer(self, result: SearchResult, index: int) -> tuple[Citation, str]:
        """Build one citation plus its expanded context text for a search hit."""
        citation = Citation(
            index=index,
            document_id=-1,
            path=str(result.path),
            title=result.title,
            chunk_index=result.chunk_index,
            page=result.metadata.get("page"),
            line_start=result.metadata.get("line_start"),
            start_sec=result.metadata.get("start_sec"),
            snippet=result.text[:200],
            kind=result.kind,
            note_id=result.note_id,
        )

        normalized_path = str(result.path).replace("\\", "/")
        row = self.store.connection.execute(
            "SELECT id FROM documents WHERE REPLACE(path, '\\', '/') = ?",
            (normalized_path,),
        ).fetchone()

        if result.kind == "note":
            citation.document_id = row["id"] if row else -1
            return citation, result.text

        if row is None:
            # shortcut: <hit whose file left the index mid-answer>, <upgrade: never in practice>
            return citation, result.text

        doc_id = row["id"]
        citation.document_id = doc_id
        page = result.metadata.get("page")
        try:
            if page is not None:
                chunks = self.store.get_context_by_page(
                    doc_id, page, max_chars=_ANSWER_DOC_CONTEXT_CHARS
                )
            else:
                chunks = self.store.get_context_window(doc_id, result.chunk_index, 4)
        except (TypeError, AttributeError):
            # shortcut: <stores without page/window helpers>, <upgrade: any v3 store>
            chunks = []
        if not chunks:
            return citation, result.text
        text = "\n\n".join(c["text"] for c in chunks)[:_ANSWER_DOC_CONTEXT_CHARS]
        return citation, text

    @staticmethod
    def _numbered_context_text(contexts: list[tuple[Citation, str]]) -> str:
        parts: list[str] = []
        for citation, text in contexts:
            header = f"[{citation.index}] Document: {citation.path}"
            if citation.page is not None:
                header += f" (page {citation.page})"
            elif citation.line_start is not None:
                header += f" (lines {citation.line_start}+)"
            elif citation.start_sec is not None:
                header += f" (at {citation.start_sec:.0f}s)"
            if citation.kind == "note":
                header = f"[{citation.index}] User note on: {citation.path}"
            parts.append(f"{header}\n{text}")
        return "\n\n".join(parts)

    @staticmethod
    def _strip_invalid_citations(answer: str, n: int) -> str:
        """Drop [k] markers that point at no context passage."""

        def _keep(match: re.Match[str]) -> str:
            return match.group(0) if int(match.group(1)) <= n else ""

        return re.sub(r"\[(\d+)\]", _keep, answer).strip()

    # ── internals ───────────────────────────────────────────────────────

    def _build_context(self, results: List[SearchResult]) -> List[dict]:
        """Retrieve context chunks for each search hit.

        Uses a hybrid strategy: small documents (<=``_SMALL_DOC_THRESHOLD`` chunks)
        are loaded in full, while larger documents use a sliding window around
        the search hit.
        """
        all_chunks: List[dict] = []
        seen: set[tuple[int, int]] = set()  # (document_id, chunk_index)

        for result in results:
            # We need the document_id - look it up via the store
            normalized_path = str(result.path).replace("\\", "/")
            row = self.store.connection.execute(
                "SELECT id FROM documents WHERE REPLACE(path, '\\', '/') = ?", (normalized_path,)
            ).fetchone()
            if row is None:
                continue
            doc_id = row["id"]

            chunk_count = self.store.get_document_chunk_count(doc_id)
            if chunk_count <= _SMALL_DOC_THRESHOLD:
                logger.debug(
                    "Small doc strategy for %s (%d chunks): loading entire document",
                    result.path,
                    chunk_count,
                )
                chunks = self.store.get_all_chunks(doc_id)
            else:
                logger.debug(
                    "Window strategy for %s (%d chunks): window=%d around chunk %d",
                    result.path,
                    chunk_count,
                    self.window_size,
                    result.chunk_index,
                )
                chunks = self.store.get_context_window(doc_id, result.chunk_index, self.window_size)

            for chunk in chunks:
                key = (doc_id, chunk["chunk_index"])
                if key not in seen:
                    seen.add(key)
                    all_chunks.append({**chunk, "document_id": doc_id, "path": str(result.path)})

        return all_chunks

    @staticmethod
    def _assemble_context_text(chunks: List[dict], results: List[SearchResult]) -> str:
        """Join chunk texts, trimming symmetrically if the total exceeds the budget."""
        # Group by document path for readability
        by_doc: dict[str, List[dict]] = {}
        for c in chunks:
            by_doc.setdefault(c["path"], []).append(c)

        parts: List[str] = []
        total_chars = 0
        for path, doc_chunks in by_doc.items():
            doc_chunks.sort(key=lambda c: c["chunk_index"])
            header = f"--- Document: {path} ---"
            parts.append(header)
            total_chars += len(header)

            for c in doc_chunks:
                text = c["text"]
                if total_chars + len(text) > _MAX_CONTEXT_CHARS:
                    remaining = _MAX_CONTEXT_CHARS - total_chars
                    if remaining > 100:
                        parts.append(text[:remaining] + " [...]")
                    break
                parts.append(text)
                total_chars += len(text)

            if total_chars >= _MAX_CONTEXT_CHARS:
                break

        return "\n\n".join(parts)

    def _generate(
        self,
        question: str,
        context: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "Answer based only on the context above:"
                ),
            },
        ]
        return self.llm.chat(messages, max_tokens=max_tokens, temperature=temperature)

    def close(self) -> None:
        """Release the underlying SQLite connection."""
        self.store.close()
