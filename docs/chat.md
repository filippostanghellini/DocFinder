---
group: Using DocFinder
heading: Ask
description: One question across the whole library, answered from retrieved pages and returned with numbered citations you can open.
docmeta: Local RAG · Updated Nov 2026
---

## Grounded answers

Ask runs hybrid retrieval, reranks the candidates and expands context along real PDF pages and Markdown tables. The model only sees those passages. Citations point at the chunk they came from, so every claim can be checked at the page, line or timestamp.

If the retrieved passages do not support an answer, DocFinder says so and shows the nearest passages instead of inventing. Invalid citation markers are stripped before rendering.

## Model tiers

<table class="kv"><thead><tr><th>Model</th><th>Fit</th></tr></thead><tbody>
  <tr><td>Qwen3.5 9B</td><td>Best answers; needs roughly 7–8 GB of free RAM. Chosen automatically on larger machines.</td></tr>
  <tr><td>Qwen3.5 4B</td><td>Balanced; the middle tier on 16 GB machines.</td></tr>
  <tr><td>Qwen3.5 2B</td><td>Safe default on 8 GB; faster and lighter, less nuanced.</td></tr>
</tbody></table>

Models are cached in `~/.cache/docfinder/models`. The app can also point at a local or remote Ollama server from Settings, with independent embedding and chat model choices.

## Privacy

Documents marked as privacy-shielded are embedded locally and blocked from remote LLMs before generation. With the default local model, no text leaves the machine at all. There is no telemetry.

## Requirements

Ask needs the optional `[rag]` extra. Without it, search still works and Ask returns a clear 503. See [Installation](install.md) for the command.
