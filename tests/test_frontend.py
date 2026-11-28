"""Tests for the frontend module."""

from __future__ import annotations

from docfinder.web.frontend import _load_template, router


class TestLoadTemplate:
    """Tests for _load_template function."""

    def test_load_template_returns_string(self) -> None:
        """Template is loaded as a string."""
        result = _load_template("index.html")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_load_template_contains_html(self) -> None:
        """Template contains valid HTML."""
        result = _load_template("index.html")
        assert "<html" in result.lower() or "<!doctype" in result.lower()
        assert "</html>" in result.lower()

    def test_load_template_contains_docfinder(self) -> None:
        """Template contains DocFinder branding."""
        result = _load_template("index.html")
        assert "DocFinder" in result


class TestRouter:
    """Tests for the frontend router."""

    def test_router_has_index_route(self) -> None:
        """Router has the index route registered."""
        routes = [route.path for route in router.routes]
        assert "/" in routes


class TestRagSettingsUiRegression:
    """Regression tests for the AI Chat (RAG) settings section behavior.

    Guards against the bugs where enabling AI Chat stopped suggesting the
    recommended model and blocked model selection while a model loads.
    """

    @property
    def template(self) -> str:
        return _load_template("index.html")

    def test_model_cards_clickable_while_busy(self) -> None:
        """Cards must attach click handlers on canRun alone, not canRun && !isDownloading."""
        t = self.template
        assert "canRun && !isDownloading" not in t
        assert (
            "if (canRun) {\n              div.addEventListener('click', () => selectRagModel(m.name));"
            in t
        )

    def test_poll_starts_for_late_auto_loads(self) -> None:
        """A load triggered after render must be picked up by startRagPollIfBusy."""
        t = self.template
        assert "function startRagPollIfBusy()" in t
        # Called right after enabling the toggle…
        assert "await loadRagModels();\n          startRagPollIfBusy();" in t
        # …and after the auto-load of an already-downloaded model.
        assert "startRagPollIfBusy();\n          });" in t

    def test_toggle_off_stops_polling(self) -> None:
        """Disabling AI Chat stops the download/load poll."""
        t = self.template
        assert "ragModelsSection.style.display = 'none';\n          stopRagPoll();" in t

    def test_recommended_fallback_when_saved_model_invalid(self) -> None:
        """A stale or unrunnable saved model falls back to the recommended tier."""
        t = self.template
        assert "selectedStillValid" in t
        assert "x.recommended && data.total_ram_mb >= x.ram_min_mb" in t

    def test_recommended_badge_uses_backend_flag(self) -> None:
        """The Recommended badge renders from the backend flag regardless of selection."""
        t = self.template
        assert (
            "if (m.recommended) badges += '<span class=\"model-badge recommended\">Recommended</span>';"
            in t
        )
        assert ".model-badge.recommended" in t


class TestShellV3:
    """DocFinder 3.0 shell: Ask view, wave identity, preview drawer, org UI."""

    @property
    def template(self) -> str:
        return _load_template("index.html")

    def test_shell_has_ask_view_and_wave_identity(self) -> None:
        t = self.template
        assert 'id="ask-section"' in t
        assert 'id="ask-input"' in t
        assert 'data-tab="ask"' in t
        assert 'id="wave-mark"' in t

    def test_shell_has_preview_drawer_and_org(self) -> None:
        t = self.template
        assert 'id="preview-drawer"' in t
        assert 'id="sidebar-collections"' in t
        assert 'id="sync-status"' in t

    def test_ask_consumes_stream_endpoint(self) -> None:
        t = self.template
        assert "/rag/ask/stream" in t
        assert '"token"' in t or "'token'" in t

    def test_preview_route_used_for_sources(self) -> None:
        t = self.template
        assert "/preview/" in t

    def test_reduced_motion_freezes_wave(self) -> None:
        t = self.template
        assert "prefers-reduced-motion: reduce" in t

    def test_legacy_views_survive(self) -> None:
        t = self.template
        for marker in (
            'id="query"',
            'id="rag-enabled"',
            "loadSettingsTab",
            "renderResult",
            "loadDocuments",
            "escHtml",
        ):
            assert marker in t, marker

    def test_notes_render_escaped(self) -> None:
        t = self.template
        assert "escHtml" in t
        assert 'id="preview-notes"' in t

    def test_search_actions_are_real_buttons(self) -> None:
        """Result actions are keyboard-focusable buttons, not text spans."""
        t = self.template
        for act in ("preview", "open", "reveal", "note", "chat"):
            assert f'<button type="button" data-act="{act}"' in t, act

    def test_search_open_payload_uses_json_null_for_missing_metadata(self) -> None:
        """Missing page/line/start_sec must be null, not the string 'null' (422)."""
        t = self.template
        assert "meta.page ? Number(meta.page) : null" in t
        assert "meta.line_start ? Number(meta.line_start) : null" in t
        assert "Number(meta.page) : 'null'" not in t

    def test_search_ask_icon_uses_the_wave_mark(self) -> None:
        t = self.template
        start = t.index('data-act="chat"')
        block = t[start : start + 600]
        assert 'class="wave-mark"' in block
        assert "wv-mid" in block
        assert "M8 32C16 38 24 26 32 32S44 38 52 32" in block

    def test_preview_drawer_stays_available_on_narrow_windows(self) -> None:
        """Below 980px the drawer overlays the content instead of disappearing."""
        t = self.template
        assert ".app-shell.preview-open #preview-drawer { display: none; }" not in t
        assert "width: min(var(--preview-w, 420px), 92vw);" in t

    def test_preview_drawer_is_resizable_up_to_the_sidebar(self) -> None:
        """The drawer has a drag handle and clamps at the left sidebar."""
        t = self.template
        assert 'id="preview-resizer"' in t
        assert "cursor: col-resize" in t
        assert "grid-template-columns: 232px minmax(0, 1fr) var(--preview-w, 334px);" in t
        assert "function previewMaxWidth()" in t
        assert "right - sidebarRight" in t
        assert "PREVIEW_MIN = 300" in t
        # Hover must not resize and a missed pointerup must not leave a stuck drag.
        assert "if (e.buttons === 0) { endPreviewResize(e); return; }" in t
        assert "window.addEventListener('pointerup', endPreviewResize);" in t

    def test_preview_body_scrolls_instead_of_clipping_pages(self) -> None:
        """Widening the drawer makes the page taller; the body must scroll, not clip."""
        t = self.template
        assert ".preview-body > * { flex-shrink: 0; }" in t
        assert ".preview-body { flex: 1; overflow: auto;" in t

    def test_preview_width_resets_to_default_on_close(self) -> None:
        """Width is not persisted: closing removes the custom size."""
        t = self.template
        assert "appShell.style.removeProperty('--preview-w');" in t
        assert "localStorage" not in t.split("function closePreview()", 1)[1].split("}", 1)[0]

    def test_preview_highlight_looks_like_a_marker_not_a_note(self) -> None:
        """The citation overlay must not draw a note-style left bar or rounded box."""
        t = self.template
        assert "box-shadow: inset 2px 0 0 var(--primary)" not in t
        assert "background: rgba(250, 204, 21, 0.28)" in t

    def test_notes_ui_is_english(self) -> None:
        t = self.template
        assert ">Modifica</button>" not in t
        assert 'title="Genera con AI"' not in t
        assert 'class="postit-source">Tu<' not in t
        assert ">Edit</button>" in t
        assert 'title="Generate with AI"' in t
        assert 'class="postit-source">You<' in t

    def test_saved_searches_feature_is_gone(self) -> None:
        t = self.template
        assert 'id="save-search-btn"' not in t
        assert ">Save search<" not in t
        assert "saved-search-chip" not in t
        assert "loadSavedSearches" not in t
        assert "/saved-searches" not in t

    def test_note_generation_stays_in_the_same_card(self) -> None:
        """Generating a note edits that note in place; it must not create a new card."""
        t = self.template
        assert "async function noteGenerate(" not in t
        assert "if (card) card.remove();" not in t
        assert "editBtn.onclick = () => beginNoteEdit(card, noteId, docId);" in t
        assert "generateNoteInto(docId, beginNoteEdit(card, noteId, docId));" in t
        # Generation starts immediately, with no intermediate prompt.
        assert "window.prompt" not in t
        assert "What do you want to remember" not in t

    def test_new_note_can_generate_immediately(self) -> None:
        """The new-note editor offers Generate with AI before saving."""
        t = self.template
        start = t.index("async function noteEditor(docId)")
        block = t[start : t.index("function openPreview", start)]
        assert 'class="postit-ai"' in block
        assert 'title="Generate with AI"' in block
        assert "generateNoteInto(docId, ta)" in block

    def test_document_chat_renders_markdown(self) -> None:
        """Assistant messages in the document chat are rendered, not plain text."""
        t = self.template
        assert "if (role === 'assistant') {" in t
        assert 'div.innerHTML = `<div class="ask-answer-text">${renderMarkdown(text)}</div>`;' in t
        assert ".chat-msg.assistant .ask-answer-text" in t
        assert "white-space: normal;" in t
        # The native Ask view still renders through the same markdown path.
        assert "answerEl.innerHTML = renderMarkdown(answerText);" in t


class TestSecurityAndCitations:
    def test_ask_answer_is_escaped_before_innerhtml(self) -> None:
        t = _load_template("index.html")
        assert "renderMarkdown(answerText)" in t
        # Markdown output is built from escaped lines, so model output can't inject HTML.
        assert "let s = escHtml(line);" in t

    def test_citations_use_the_real_chunk_index(self) -> None:
        t = _load_template("index.html")
        assert "src.chunk_index" in t
