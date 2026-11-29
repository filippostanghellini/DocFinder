---
group: Using DocFinder
description: One Python process, one SQLite file, no service to run. Parsing fans out to workers; embedding, storage and retrieval stay in one local store.
docmeta: Pipeline · Updated Nov 2026
---

## Two paths, one store

Indexing writes; asking reads. They meet in the same SQLite file and the same 768-dimensional space, which is why a folder indexed from the CLI is immediately visible in the desktop window.

<div class="arch-wrap">
<svg class="arch" viewBox="0 0 600 348" role="img" aria-labelledby="archflow-title archflow-desc">
  <title id="archflow-title">Indexing and query paths in DocFinder</title>
  <desc id="archflow-desc">Files are parsed, chunked and embedded into a shared SQLite store. A question is embedded, retrieves from the store, is reranked, and becomes a cited answer.</desc>
  <defs>
    <marker id="ahi" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L6 3L0 6z" fill="var(--df-ink3)"/></marker>
    <marker id="ahq" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L6 3L0 6z" fill="var(--df-peri)"/></marker>
  </defs>
  <text class="lane" x="12" y="14">01 / INDEX</text>
  <rect class="node" x="12" y="26" width="120" height="48"/>
  <text class="t" x="24" y="48">Files</text><text class="s" x="24" y="63">folders watched</text>
  <rect class="node" x="164" y="26" width="120" height="48"/>
  <text class="t" x="176" y="48">Parse</text><text class="s" x="176" y="63">format-aware</text>
  <rect class="node" x="316" y="26" width="120" height="48"/>
  <text class="t" x="328" y="48">Chunk</text><text class="s" x="328" y="63">page · line · 30s</text>
  <rect class="opt" x="464" y="22" width="128" height="56"/>
  <rect class="node" x="468" y="26" width="120" height="48"/>
  <text class="t" x="480" y="48">Embed</text><text class="s" x="480" y="63">768-d · + towers</text>
  <path class="link" d="M134 50H160" marker-end="url(#ahi)"/>
  <path class="link" d="M286 50H312" marker-end="url(#ahi)"/>
  <path class="link" d="M438 50H464" marker-end="url(#ahi)"/>
  <path class="link" d="M528 74V108H430V138" marker-end="url(#ahi)"/>
  <rect class="store" x="170" y="142" width="260" height="56"/>
  <text class="st" x="184" y="166">SQLite store</text>
  <text class="ss" x="184" y="182">one file · WAL · chunks + vectors</text>
  <path class="link q" d="M300 198V222H224V248" marker-end="url(#ahq)"/>
  <text class="lane q" x="12" y="236">02 / QUERY</text>
  <rect class="node" x="12" y="252" width="120" height="48"/>
  <text class="t" x="24" y="274">Question</text><text class="s" x="24" y="289">embedded locally</text>
  <rect class="node" x="164" y="252" width="120" height="48"/>
  <text class="t" x="176" y="274">Retrieve</text><text class="s" x="176" y="289">vector + lexical</text>
  <rect class="node" x="316" y="252" width="120" height="48"/>
  <text class="t" x="328" y="274">Rerank</text><text class="s" x="328" y="289">cross-encoder</text>
  <rect class="node" x="468" y="252" width="120" height="48"/>
  <text class="t" x="480" y="274">Answer</text><text class="s" x="480" y="289">with citations</text>
  <path class="link q" d="M134 276H160" marker-end="url(#ahq)"/>
  <path class="link q" d="M286 276H312" marker-end="url(#ahq)"/>
  <path class="link q" d="M438 276H464" marker-end="url(#ahq)"/>
</svg>
</div>

<p class="figcap"><b>Ink</b> is the indexing path; <b style="color:var(--df-peri)">periwinkle</b> is the query path. The filled bar is the only state both paths share.</p>

## Storage & invalidation

The index is a single SQLite database, by default under `~/Documents/DocFinder/docfinder.db`. Vectors are numpy arrays in a blob column; similarity is computed in numpy, not in SQL. There is no external vector database.

A model change wipes chunks and documents on the next index because vectors from different models are not comparable. Re-indexing a changed file updates it in place, so ids, tags, favorites and notes survive.

<div class="note"><span class="nt">Why SQLite</span><p>One file, portable, no server, and fast enough for local libraries. The trade-off is that similarity is a linear scan; the project favors simplicity and predictable memory over an approximate index.</p></div>
