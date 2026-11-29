# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for DocFinder desktop application.

This spec file configures PyInstaller to bundle DocFinder as a standalone
desktop application with all dependencies included.

Usage:
    pyinstaller DocFinder.spec

The output will be in the dist/ directory.
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, collect_all

# Determine the project root
SPEC_ROOT = Path(SPECPATH)

# Collect all necessary data files
datas = []
binaries = []

# Include HTML templates
datas += [(str(SPEC_ROOT / "src" / "docfinder" / "web" / "templates"), "docfinder/web/templates")]

# Include Logo
if (SPEC_ROOT / "Logo.png").exists():
    datas += [(str(SPEC_ROOT / "Logo.png"), ".")]

# Collect sentence-transformers model data
datas += collect_data_files("sentence_transformers")

# Collect ONNX runtime data
datas += collect_data_files("onnxruntime")

# Collect optimum data
datas += collect_data_files("optimum")

# Collect torch data files (required for CUDA stubs on macOS)
# Use collect_all to get everything torch needs (data, binaries, submodules)
torch_datas, torch_binaries, torch_hiddenimports = collect_all("torch")
datas += torch_datas

# Include torch subpackages explicitly (required by transformers dynamic imports)
import torch
import os
torch_path = os.path.dirname(torch.__file__)

# torch.cuda is required even on non-CUDA platforms - copy as data files
# to ensure they end up as real files not symlinks
torch_cuda_path = os.path.join(torch_path, "cuda")
if os.path.exists(torch_cuda_path):
    # Walk the torch/cuda directory and add each file explicitly
    for root, dirs, files in os.walk(torch_cuda_path):
        for f in files:
            if f.endswith(('.py', '.pyi', '.typed')):
                src = os.path.join(root, f)
                rel_dir = os.path.relpath(root, torch_path)
                datas += [(src, os.path.join("torch", rel_dir))]
    
# torch.backends is also needed
torch_backends_path = os.path.join(torch_path, "backends")
if os.path.exists(torch_backends_path):
    for root, dirs, files in os.walk(torch_backends_path):
        for f in files:
            if f.endswith(('.py', '.pyi', '.typed')):
                src = os.path.join(root, f)
                rel_dir = os.path.relpath(root, torch_path)
                datas += [(src, os.path.join("torch", rel_dir))]

# Hidden imports for dynamic imports
hiddenimports = [
    # Sentence transformers and dependencies
    "sentence_transformers",
    "sentence_transformers.models",
    "transformers",
    "transformers.models",
    "tokenizers",
    "huggingface_hub",
    # ONNX runtime
    "onnxruntime",
    "onnxruntime.transformers",
    # Web framework
    "fastapi",
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "starlette",
    "starlette.routing",
    "starlette.middleware",
    "pydantic",
    # GUI - pywebview and its platform backends
    "webview",
    "webview.platforms",
    "webview.platforms.gtk",
    # GTK/GObject for Linux (pywebview backend)
    "gi",
    "gi.repository",
    "gi.repository.Gtk",
    "gi.repository.Gdk",
    "gi.repository.GLib",
    "gi.repository.GObject",
    "gi.repository.WebKit2",
    # PDF processing
    "pypdf",
    # Rich console
    "rich",
    "rich.console",
    "rich.table",
    # Typer CLI
    "typer",
    "click",
    # Numpy and scipy
    "numpy",
    "scipy",
    "scipy.spatial",
    "scipy.spatial.distance",
    # Torch (for sentence-transformers fallback)
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.cuda",
    "torch.backends",
    "torch.backends.cuda",
    "torch.backends.cudnn",
    "torch.backends.mps",
    "torch.utils",
    "torch.utils.data",
    # Tqdm progress bars
    "tqdm",
    "tqdm.auto",
    # Additional dependencies
    "mpmath",
    "sympy",
    "safetensors",
    "filelock",
    "packaging",
    "regex",
    "requests",
    "urllib3",
    "certifi",
    "charset_normalizer",
    "idna",
    # Reranker cross-encoder
    "docfinder.index.reranker",
]

# Collect all submodules for complex packages
hiddenimports += collect_submodules("sentence_transformers")
hiddenimports += collect_submodules("transformers")
hiddenimports += collect_submodules("onnxruntime")
hiddenimports += collect_submodules("uvicorn")
hiddenimports += collect_submodules("fastapi")
hiddenimports += collect_submodules("starlette")
hiddenimports += collect_submodules("torch")
hiddenimports += collect_submodules("torchvision")

# Linux: bundle PyGObject, but use the host GTK/GLib/WebKit stack. The frozen
# app must not shadow the host GLib: WebKitGTK/GStreamer are linked against it
# and fail with undefined symbols when an older bundled copy is found first.
if sys.platform.startswith("linux"):
    try:
        import gi  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyGObject is required to build the Linux desktop app. Install it for "
            "the build Python with 'pip install pygobject>=3.58' "
            "(see .github/workflows/build-desktop.yml)."
        ) from exc

    from importlib.metadata import PackageNotFoundError, version as _package_version

    try:
        _pygobject_version = tuple(
            int(part) for part in _package_version("pygobject").split(".")[:2]
        )
    except PackageNotFoundError as exc:
        raise SystemExit(
            "PyGObject must be installed with pip: 'pip install pygobject>=3.58'."
        ) from exc
    if _pygobject_version < (3, 58):
        raise SystemExit(
            "PyGObject >= 3.58 is required for the host Gio/GTK version. "
            "Install it with 'pip install pygobject>=3.58'."
        )

    hiddenimports += collect_submodules("gi")
    gi_datas, gi_binaries, gi_hiddenimports = collect_all("gi")
    datas += gi_datas
    binaries += gi_binaries
    hiddenimports += gi_hiddenimports

# Platform-specific configurations
if sys.platform == "darwin":
    icon_file = str(SPEC_ROOT / "resources" / "DocFinder.icns")
    if not Path(icon_file).exists():
        icon_file = None
elif sys.platform == "win32":
    icon_file = str(SPEC_ROOT / "resources" / "DocFinder.ico")
    if not Path(icon_file).exists():
        icon_file = None
else:
    icon_file = None

# Analysis
a = Analysis(
    [str(SPEC_ROOT / "src" / "docfinder" / "gui.py")],
    pathex=[str(SPEC_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude unnecessary packages to reduce size
        "matplotlib",
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "wx",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "sphinx",
        "docutils",
        # Exclude CUDA/GPU libraries from bundle (user's system provides these)
        "nvidia",
        "nvidia.cublas",
        "nvidia.cuda_runtime",
        "nvidia.cuda_nvrtc",
        "nvidia.cudnn",
        "nvidia.cufft",
        "nvidia.curand",
        "nvidia.cusolver",
        "nvidia.cusparse",
        "nvidia.nccl",
        "nvidia.nvtx",
        "nvidia.nvjitlink",
        "triton",
        "torch.cuda",
        "torch.distributed",
    ],
    noarchive=False,
    optimize=0,
)

# Use the host GTK/GLib/GIO libraries and typelibs: they must match the host
# WebKitGTK/GStreamer. Bundling an older copy makes WebKit fail to load with
# undefined symbols (e.g. g_sort_array) or mismatched GI types.
if sys.platform.startswith("linux"):
    _host_gtk_libs = (
        "libglib-2.0.so",
        "libgobject-2.0.so",
        "libgio-2.0.so",
        "libgmodule-2.0.so",
        "libgthread-2.0.so",
        "libgtk-3.so",
        "libgdk-3.so",
        "libgdk_pixbuf-2.0.so",
        "libatk-1.0.so",
        "libatk-bridge-2.0.so",
        "libatspi.so",
        "libpango-1.0.so",
        "libpangocairo-1.0.so",
        "libpangoft2-1.0.so",
        "libpangoxft-1.0.so",
        "libcairo.so",
        "libcairo-gobject.so",
        "libcairo-script-interpreter.so",
        "libharfbuzz.so",
        "libharfbuzz-gobject.so",
        "libharfbuzz-icu.so",
        "libharfbuzz-subset.so",
        "libfontconfig.so",
        "libfreetype.so",
        "libepoxy.so",
        "libxkbcommon.so",
        "libwayland-client.so",
        "libwayland-cursor.so",
        "libwayland-egl.so",
        "libgirepository-1.0.so",
        "libgirepository-2.0.so",
    )
    a.binaries = [
        entry
        for entry in a.binaries
        if not os.path.basename(entry[0]).startswith(_host_gtk_libs)
    ]
    a.datas = [entry for entry in a.datas if not entry[0].startswith("gi_typelibs")]
    _host_gi_hooks = {
        "pyi_rth_gdkpixbuf.py",
        "pyi_rth_gi.py",
        "pyi_rth_gio.py",
        "pyi_rth_glib.py",
        "pyi_rth_gtk.py",
    }
    a.scripts = [
        entry for entry in a.scripts if os.path.basename(entry[1]) not in _host_gi_hooks
    ]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DocFinder",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # Windowed mode, no console
    disable_windowed_traceback=False,
    argv_emulation=True if sys.platform == "darwin" else False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="DocFinder",
)

# macOS app bundle
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="DocFinder.app",
        icon=icon_file,
        bundle_identifier="com.docfinder.app",
        info_plist={
            "CFBundleName": "DocFinder",
            "CFBundleDisplayName": "DocFinder",
            "CFBundleVersion": "1.1.1",
            "CFBundleShortVersionString": "1.1.2",
            "CFBundleIdentifier": "com.docfinder.app",
            "CFBundlePackageType": "APPL",
            "CFBundleSignature": "DCFN",
            "LSMinimumSystemVersion": "10.15.0",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,  # Support dark mode
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "PDF Document",
                    "CFBundleTypeExtensions": ["pdf"],
                    "CFBundleTypeRole": "Viewer",
                }
            ],
        },
    )
