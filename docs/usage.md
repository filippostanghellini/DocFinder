---
group: Using DocFinder
description: A desktop window, a local web UI and a CLI over the same index. The Spotlight overlay is the fast path when you are already working.
docmeta: Desktop · web · CLI · Updated Nov 2026
---

## Three surfaces, one index

The desktop app and the web UI read the same SQLite file. You can index from the CLI in the morning and ask from the desktop window in the afternoon; no sync step is required.

<div class="code"><div class="code-head"><span>shell</span><button type="button">Copy</button></div><pre>make run            <span class="c"># desktop (pywebview)</span>
make run-web        <span class="c"># http://127.0.0.1:8000</span>
docfinder search <span class="p">"renewal clause"</span> --top-k 10</pre></div>

## Indexing

Choose a folder in the Library view. Parsing runs in worker processes; unchanged files are skipped, and re-indexing updates documents in place. Tags, favorites and notes survive a re-index because the document id does not change.

Watched folders stay in sync while the app is open. Moves and deletes are handled; a reconcile at startup catches up on changes made while DocFinder was closed.

## Searching

Search the whole index or narrow it by folder, tag, favorite or notes. Results show the page, line or timestamp and a relative score. Preview opens the exact passage in the right-hand drawer; Open hands the file to the system.

## Keyboard

<table class="kv"><thead><tr><th>Shortcut</th><th>Action</th></tr></thead><tbody>
  <tr><td class="k">⌥ D</td><td>Summon the Spotlight overlay from any app (configurable).</td></tr>
  <tr><td class="k">⌘ K</td><td>Focus the search field in the main window.</td></tr>
  <tr><td class="k">↵</td><td>Open the selected result at its page or line.</td></tr>
  <tr><td class="k">⌘ ↵</td><td>Reveal the file in Finder or Explorer.</td></tr>
  <tr><td class="k">Esc</td><td>Close the overlay or the preview drawer.</td></tr>
</tbody></table>

<p class="mono">On Windows and Linux, use Ctrl instead of ⌘ and Alt instead of ⌥.</p>

## Notes & tags

Notes are first-class documents: a note can surface the document it belongs to even when the query only matches the note's words. Tags are manual collections; a document can belong to several. Both are stored beside the index, not inside the original file.
