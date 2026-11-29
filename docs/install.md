---
group: Getting started
description: Download a desktop build for macOS, Windows or Linux, or run the whole thing from source. DocFinder keeps the index and the models on your disk.
docmeta: 4 min read · Python 3.10+ · Updated Nov 2026
---

## Download a build {: #download }

Pick the build for your machine. The link starts the file directly; no account and no release page. The first launch asks for a folder to index; the embedding model downloads once and is cached locally.

<div class="dl-table">
  <div class="dl-row"><span class="os">macOS</span><span class="req">13+ · Apple Silicon or Intel · Metal</span><a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-macOS.dmg" download>Download .dmg ↓</a></div>
  <div class="dl-row"><span class="os">Windows</span><span class="req">10 / 11 · 64-bit · CUDA optional</span><a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Windows-Setup.exe" download>Download .exe ↓</a></div>
  <div class="dl-row"><span class="os">Linux</span><span class="req">x86_64 · AppImage · CUDA / ROCm optional</span><a href="https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Linux-x86_64.AppImage" download>Download .AppImage ↓</a></div>
</div>

<div class="note"><span class="nt">Note</span><p>Builds are attached to the latest published release. If a release is still in progress, the previous build is served until the new assets finish uploading. The full list with notes is on <a class="inline" href="https://github.com/filippostanghellini/DocFinder/releases">GitHub Releases</a>.</p></div>

<div class="note"><span class="nt">Linux runtime</span><p>The AppImage renders through the system GTK 3 / WebKitGTK 4.1. On Arch-based systems (EndeavourOS, Manjaro): <code>sudo pacman -S fuse3 gobject-introspection-runtime webkit2gtk-4.1</code>. On Debian/Ubuntu: <code>sudo apt install libwebkit2gtk-4.1-0 gir1.2-webkit2-4.1 libgirepository-2.0-0</code>. If FUSE is unavailable, start the AppImage with <code>--appimage-extract-and-run</code>.</p></div>

## Run from source {: #source }

Requires **Python 3.10+** and **make**. Setup creates an isolated `.venv` and installs the desktop, web and CLI tools.

<div class="code"><div class="code-head"><span>shell</span><button type="button">Copy</button></div><pre><span class="c"># clone and install</span>
git clone https://github.com/filippostanghellini/DocFinder.git
cd DocFinder
make setup          <span class="c"># venv + [dev,web,gui]</span>

<span class="c"># launch</span>
make run            <span class="c"># desktop window</span>
make run-web        <span class="c"># http://127.0.0.1:8000</span></pre></div>

For headless use, the CLI has the same index on disk:

<div class="code"><div class="code-head"><span>shell</span><button type="button">Copy</button></div><pre>docfinder index ~/Documents
docfinder search <span class="p">"termination clause"</span>
docfinder web --port 8000</pre></div>

## Enable local AI chat {: #rag }

The `[rag]` extra installs `llama-cpp-python` and the local GGUF runtime. Without it the app still searches; Ask returns a clear 503 instead of failing quietly.

<div class="code"><div class="code-head"><span>shell</span><button type="button">Copy</button></div><pre>source .venv/bin/activate
pip install -e <span class="p">".[rag]"</span>

<span class="c"># optional: use an Ollama server instead</span>
ollama serve</pre></div>

<div class="note"><span class="nt">Choose a model</span><p>DocFinder picks a Qwen3.5 tier from available RAM: 9B, 4B or 2B. Models live in <code>~/.cache/docfinder/models</code> and can be changed in Settings. A 9B model needs roughly 7–8 GB of free RAM; the 2B tier is the safe default on 8 GB machines.</p></div>

Next: [supported formats](formats.md) or [how the pipeline fits together](architecture.md).
