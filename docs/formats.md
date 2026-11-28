---
group: Getting started
description: Every file type is parsed into its natural unit — PDF pages, slides, worksheets, email messages, line-tracked code, rendered scans and 30-second audio windows.
docmeta: Text · vision · audio · Updated Nov 2026
---

## Documents & e-books

PDF page numbers are preserved and embedded tables become Markdown. Word and OpenDocument group paragraphs; EPUB splits by spine chapter; Markdown splits by heading.

<div class="exts">.pdf&nbsp; .docx&nbsp; .doc&nbsp; .odt&nbsp; .rtf&nbsp; .epub&nbsp; .md&nbsp; .txt&nbsp; .rst&nbsp; .tex</div>

## Spreadsheets & presentations

Excel workbooks are read sheet by sheet; CSV and TSV become 40-row Markdown tables; PowerPoint indexes slide by slide and OpenDocument drawings become pages.

<div class="exts">.xlsx&nbsp; .ods&nbsp; .csv&nbsp; .tsv&nbsp; .pptx&nbsp; .ppt&nbsp; .odp&nbsp; .odg</div>

## Email & web

EML and MBOX keep sender, recipients and date; HTML pages are reduced to readable text before chunking.

<div class="exts">.eml&nbsp; .mbox&nbsp; .html&nbsp; .htm</div>

## Source code

Code is indexed with line numbers, so a result can open the editor at the matched line. Over twenty languages are recognized, including Python, TypeScript, Rust, Go, SQL and shell.

## Images, audio & video

Scanned PDFs and standalone images use the optional vision tower; OCR runs locally. Audio and video soundtracks are sliced into overlapping 30-second windows with timestamps. Both towers share the same 768-dimensional space, so enabling them never invalidates the index.

<div class="exts">.png&nbsp; .jpg&nbsp; .jpeg&nbsp; .webp&nbsp; .tiff&nbsp; .bmp&nbsp; .wav&nbsp; .mp3&nbsp; .m4a&nbsp; .flac&nbsp; .mp4&nbsp; .mov&nbsp; .mkv</div>

<div class="note"><span class="nt">Optional towers</span><p>Vision and audio add roughly 190 MB and 310 MB of model weights. Text, Office and code work with the base 270M model alone. See <a class="inline" href="../chat/">Ask</a> for model tiers and <a class="inline" href="../install/">Installation</a> for setup.</p></div>
