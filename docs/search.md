---
group: Using DocFinder
description: Meaning first, exact words second, then a multilingual rerank. Search is designed to be useful before it is clever.
docmeta: Hybrid retrieval · Updated Nov 2026
---

## How ranking works

Every query is embedded into the same 768-dimensional space as your documents. Cosine similarity finds passages that mean the same thing; a lexical pass catches names, numbers and error strings that embeddings can blur; a multilingual cross-encoder then reorders the top candidates.

- **Vector** — meaning, across languages and paraphrases.
- **Lexical** — exact tokens and identifiers.
- **Rerank** — the cross-encoder scores the final order.

## Filters

Folders, tags, favorites and notes filter the same query without rebuilding the index. The filter is applied after retrieval, so a narrow folder still returns the best passages inside it.

## Scores are relative

The number beside a result ranks it against the other results for that query. It is not a probability and should not be compared across queries. A low top score usually means the library has no good passage, not that the search failed.

<div class="note"><span class="nt">Stale index</span><p>If the embedding model changes, the stored vectors are no longer comparable. Search returns an explicit 409 and asks you to re-index; it does not silently mix models.</p></div>

## From the CLI

<div class="code"><div class="code-head"><span>shell</span><button type="button">Copy</button></div><pre>docfinder search <span class="p">"data retention policy"</span>
docfinder search <span class="p">"invoice 2026"</span> --top-k 20
docfinder search <span class="p">"retry backoff"</span> --folder ~/Code</pre></div>
