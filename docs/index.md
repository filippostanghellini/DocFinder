---
hide:
  - navigation
  - toc
---

<div class="df-home">

  <section class="df-wrap hero">
    <div class="hero-copy">
      <div class="kicker">DocFinder · local-first</div>
      <h1>Search by meaning. <em>Answer on device.</em></h1>
      <p class="hero-sub">DocFinder indexes the PDFs, Office files, scans, audio and code already on your computer — then answers with the page each sentence came from. Nothing leaves the machine unless you point it at a remote model.</p>
      <div class="hero-actions">
        <a class="btn" data-dl href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-macOS.dmg"><span data-dl-label="Download for {os}">Download for desktop</span> <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11m-4.5-4.5L12 15l4.5-4.5M5 19.5h14"/></svg></a>
        <a class="text-link" href="overview/">Read the docs →</a>
      </div>
      <p class="meta-line">macOS · Windows · Linux &nbsp;/&nbsp; AGPL-3.0</p>
    </div>

    <div class="plate" aria-label="Search result example">
      <div class="plate-head"><span>Search / notice period</span><span>6 passages · 0.42s</span></div>
      <div class="plate-q"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.2-3.2"/></svg><b>notice period</b><span class="cursor"></span></div>
      <div class="result"><span class="n">01</span><div><h3>Master Services Agreement</h3><span class="rmeta">PDF · p. 7</span><p>“…either party may terminate upon <mark>thirty (30) days’ prior written notice</mark> to the other party…”</p></div><span class="score">0.91</span></div>
      <div class="result"><span class="n">02</span><div><h3>Lease Agreement 2026</h3><span class="rmeta">PDF · p. 12</span><p>“…tenant shall give the landlord a <mark>sixty (60) day notice period</mark> before vacating…”</p></div><span class="score">0.87</span></div>
      <div class="result"><span class="n">03</span><div><h3>Supplier terms — Northwind</h3><span class="rmeta">DOCX · p. 3</span><p>“…the <mark>notice period</mark> for price adjustments is fourteen days from written communication…”</p></div><span class="score">0.79</span></div>
      <div class="plate-foot"><span>Open ⌘↩ · Preview ⌘P</span><span>Local index</span></div>
    </div>
  </section>

  <div class="df-wrap hero-rule"><svg class="df-mark" aria-hidden="true"><use href="#df-w"/></svg><i></i></div>

  <section class="df-wrap section">
    <div class="sec-head">
      <div><div class="kicker">How it works</div><h2>One library. Three currents.</h2></div>
      <p>The three lines in the mark are the three things DocFinder does. Each one stands on the other: index first, search what you indexed, ask what you searched.</p>
    </div>
    <ol class="currents">
      <li><span class="n">01</span><div><h3>Index</h3><p>Point it at a folder. DocFinder reads PDFs and Office files, turns tables into Markdown, OCRs scanned pages locally, and slices audio into 30-second windows. Incremental by design: only new or changed files are touched, and re-indexing preserves your tags and notes.</p></div><svg class="sig" width="38" height="38" viewBox="0 0 64 64" aria-hidden="true"><path d="M8 20C16 14 24 26 32 20S48 14 56 20" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" fill="none"/></svg></li>
      <li><span class="n">02</span><div><h3>Search</h3><p>Hybrid retrieval: 768-dimensional embeddings for meaning, lexical matching for names and numbers, then a multilingual cross-encoder rerank. Filter by folder, tag or favorite without re-indexing anything.</p></div><svg class="sig" width="38" height="38" viewBox="0 0 64 64" aria-hidden="true"><path d="M8 20C16 14 24 26 32 20S48 14 56 20" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" fill="none"/><path d="M8 32C16 38 24 26 32 32S44 38 52 32" stroke="var(--df-peri)" stroke-width="4.5" stroke-linecap="round" fill="none"/></svg></li>
      <li><span class="n">03</span><div><h3>Ask</h3><p>One question across the whole library. The answer is grounded in retrieved pages and carries numbered citations you can open. Qwen3.5 runs locally; Ollama is optional. If confidence is low, it says so instead of inventing.</p></div><svg class="sig" width="38" height="38" viewBox="0 0 64 64" aria-hidden="true"><path d="M8 20C16 14 24 26 32 20S48 14 56 20" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" fill="none"/><path d="M8 32C16 38 24 26 32 32S44 38 52 32" stroke="var(--df-peri)" stroke-width="4.5" stroke-linecap="round" fill="none"/><path d="M8 44C16 38 24 50 32 44S44 38 48 44" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" fill="none"/></svg></li>
    </ol>
  </section>

  <section class="df-wrap specimen">
    <div class="answer-card">
      <div class="head"><svg aria-hidden="true"><use href="#df-w"/></svg><span>Ask / Master Services Agreement</span></div>
      <div class="q"><b>Q</b>What are the termination terms in the Master Services Agreement?</div>
      <div class="a">Either party may terminate for convenience with <em>thirty days’ written notice</em>. Termination for cause requires a fifteen-day cure period after written notice of a material breach.<sup>[1]</sup> Fees for work performed through the termination date remain payable.<sup>[2]</sup></div>
      <div class="src"><span class="sn">1</span><div><b>Master Services Agreement</b><span>PDF · p. 7</span> “…either party may terminate this Agreement upon thirty (30) days’ prior written notice…”</div></div>
      <div class="src"><span class="sn">2</span><div><b>Master Services Agreement</b><span>PDF · p. 9</span> “…fees accrued through the effective date of termination shall be paid within fifteen days…”</div></div>
    </div>
    <div class="spec-copy">
      <div class="kicker">Grounded answers</div>
      <h2>The answer keeps its receipts.</h2>
      <p>Every Ask response is built from passages, not vibes. Citations open the exact page, line or timestamp. If the library does not contain an answer, DocFinder shows the nearest passages and says what it could not find.</p>
      <ul class="spec-list">
        <li><span>Citations</span><b>Page · line · timestamp</b></li>
        <li><span>Context</span><b>PDF pages and Markdown tables</b></li>
        <li><span>Models</span><b>Qwen3.5 2B / 4B / 9B · Ollama</b></li>
        <li><span>Cloud</span><b>None required</b></li>
      </ul>
    </div>
  </section>

  <section class="df-wrap section" id="specs">
    <div class="sec-head">
      <div><div class="kicker">Specification</div><h2>Under the hood.</h2></div>
      <p>A single local vector space for text, scans, sound and code. Optional towers share the same 768 dimensions, so turning one on never invalidates the index.</p>
    </div>
    <dl class="spec-table">
      <div><dt>Embedding</dt><dd><b>EmbeddingGemma 2</b> · 768 dimensions · 100+ languages</dd></div>
      <div><dt>Formats</dt><dd>PDF, Office, ODF, EPUB, email, source code, images, audio and video</dd></div>
      <div><dt>Vision / Audio</dt><dd>Optional +170M and +300M towers · same vector space</dd></div>
      <div><dt>Hardware</dt><dd>Apple Metal · NVIDIA CUDA · AMD ROCm · CPU</dd></div>
      <div><dt>Privacy</dt><dd><b>Local by default</b> · zero telemetry · per-folder shield</dd></div>
      <div><dt>License</dt><dd>AGPL-3.0-or-later</dd></div>
    </dl>
    <a class="spec-link" href="architecture/">Read the architecture →</a>
  </section>

  <section class="install" id="install">
    <div class="df-wrap install-in">
      <div>
        <div class="kicker">Install</div>
        <h2>Run it locally.</h2>
        <p>Download a desktop build, or run from source. The index, the models and your notes stay on your disk. No account, no subscription, no telemetry.</p>
        <p class="releases">All builds on <a href="https://github.com/filippostanghellini/DocFinder/releases/latest">GitHub Releases ↗</a></p>
      </div>
      <div>
        <div class="plats">
          <a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-macOS.dmg" download>macOS <span>.dmg · Apple Silicon / Intel</span></a>
          <a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Windows-Setup.exe" download>Windows <span>.exe · 64-bit</span></a>
          <a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Linux-x86_64.AppImage" download>Linux <span>.AppImage · x86_64</span></a>
          <a href="install/#source">From source <span>Python 3.10+ · make</span></a>
        </div>
        <p class="direct">Direct files · no account, no redirect</p>
      </div>
    </div>
    <svg class="big-wave" viewBox="0 0 64 64" aria-hidden="true"><path d="M8 20C16 14 24 26 32 20S48 14 56 20" stroke="currentColor" stroke-width="3" stroke-linecap="round" fill="none"/><path d="M8 32C16 38 24 26 32 32S44 38 52 32" stroke="currentColor" stroke-width="3" stroke-linecap="round" fill="none"/><path d="M8 44C16 38 24 50 32 44S44 38 48 44" stroke="currentColor" stroke-width="3" stroke-linecap="round" fill="none"/></svg>
  </section>

</div>
