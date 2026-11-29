#!/usr/bin/env python
"""Generate the macOS Squircle app icon for the three-wave identity.

Renders the app's wave mark (same geometry as the in-app logo and the chat
avatar: white outer lines, brand-violet middle line) onto the dark
Apple-squircle background (824x824 box on a 1024x1024 canvas, ~10%
transparent margin) with the spec tile gradient and a specular rim highlight.

Usage:
    .venv/bin/python scripts/make_icon.py [output.png ...]

Defaults to Logo.png in the project root. Requires Pillow + PyMuPDF + numpy
(dev tools only; not runtime dependencies of DocFinder).
"""

from __future__ import annotations

import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# The app's wave mark (viewBox 0 0 64 64), identical to the in-app logo:
# long / medium / short lines, the middle one is the brand "active" line.
SYMBOL_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" '
    'viewBox="0 0 64 64" fill="none">'
    '<path d="M8 20C16 14 24 26 32 20S48 14 56 20" stroke="#FFFFFF" '
    'stroke-width="4.5" stroke-linecap="round"/>'
    '<path d="M8 32C16 38 24 26 32 32S44 38 52 32" stroke="#818CF8" '
    'stroke-width="4.5" stroke-linecap="round"/>'
    '<path d="M8 44C16 38 24 50 32 44S44 38 48 44" stroke="#FFFFFF" '
    'stroke-width="4.5" stroke-linecap="round"/></svg>'
)

SIZE = 1024
BOX = 824  # Apple HIG: 824x824 squircle on a 1024x1024 canvas (80% grid)
RADIUS = 185
PAD = (SIZE - BOX) // 2  # 100px transparent margin on each side
# The wave mark is wide and short; this box makes its visual width ~72% of
# the squircle plate, so it stays legible at dock and favicon sizes.
SYMBOL_BOX_PX = 720


def render_symbol(box_px: int) -> Image.Image:
    """Rasterize the SVG symbol scaled to ``box_px`` (4x supersampled)."""
    scale = box_px / 64.0 * 4
    doc = fitz.open(stream=SYMBOL_SVG.encode(), filetype="svg")
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=True)
    if pix.n < 4:
        raise RuntimeError("Symbol SVG rendered without alpha")
    img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    if img.size != (int(box_px * 4), int(box_px * 4)):
        raise RuntimeError(f"unexpected symbol raster size: {img.size}")
    return img.resize((box_px, box_px), Image.Resampling.LANCZOS)


def squircle_mask() -> np.ndarray:
    """Antialiased squircle alpha mask (824px box, continuous-corner feel)."""
    ss = 2
    mask = Image.new("L", (SIZE * ss, SIZE * ss), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(
        [PAD * ss, PAD * ss, (PAD + BOX) * ss, (PAD + BOX) * ss],
        radius=RADIUS * ss,
        fill=255,
    )
    return np.array(mask.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def build_bg() -> np.ndarray:
    """Spec tile gradient: #0B0E20 -> #121631 (55%) -> #2A1E5C (145deg)."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    t = (xx + yy) / (2.0 * SIZE)
    stops = ((0.0, (11, 14, 32)), (0.55, (18, 22, 49)), (1.0, (42, 30, 92)))
    out = np.empty((SIZE, SIZE, 3), dtype=np.float32)
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        seg = (t >= t0) & (t <= t1)
        f = ((t[seg] - t0) / (t1 - t0))[..., None]
        out[seg] = np.array(c0) * (1 - f) + np.array(c1) * f
    return out.clip(0, 255).astype(np.uint8)


def make_icon() -> Image.Image:
    mask = squircle_mask()
    shadow = np.zeros((SIZE, SIZE), dtype=np.uint8)
    shadow[14:, :] = mask[:-14, :]
    shadow = Image.fromarray(shadow).filter(ImageFilter.GaussianBlur(24))
    sh_arr = np.array(shadow, dtype=np.float32) * 0.55
    shadow_layer = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    shadow_layer[:, :, 3] = sh_arr.clip(0, 255).astype(np.uint8)

    bg = build_bg()
    bg_layer = np.dstack([bg, mask[..., None]])

    symbol_layer = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    symbol = np.array(render_symbol(SYMBOL_BOX_PX), dtype=np.uint8)
    # The SVG content barycenter already sits at the box center (verified by
    # the white-symbol bbox check below), so a straight centered paste is exact.
    off = (SIZE - SYMBOL_BOX_PX) // 2
    symbol_layer[off : off + SYMBOL_BOX_PX, off : off + SYMBOL_BOX_PX] = symbol

    rim = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    rim_draw = ImageDraw.Draw(rim)
    rim_draw.rounded_rectangle(
        [PAD + 1, PAD + 1, PAD + BOX - 1, PAD + BOX - 1],
        radius=RADIUS,
        outline=(255, 255, 255, 48),
        width=3,
    )

    out = Image.alpha_composite(Image.fromarray(shadow_layer, "RGBA"), Image.fromarray(bg_layer, "RGBA"))
    out = Image.alpha_composite(out, Image.fromarray(symbol_layer, "RGBA"))
    out = Image.alpha_composite(out, rim)
    return out.convert("RGBA")


def self_check(icon: Image.Image) -> None:
    """Fail loudly if the icon breaks the Apple HIG squircle contract."""
    arr = np.array(icon)
    assert icon.size == (SIZE, SIZE), f"wrong size: {icon.size}"
    corners = [(0, 0), (SIZE - 1, 0), (0, SIZE - 1), (SIZE - 1, SIZE - 1)]
    assert all(arr[y, x, 3] == 0 for x, y in corners), "safety margin not transparent"
    inset = 2  # sample just inside the edge: the AA ramp keeps the boundary pixel semi-transparent
    for x, y in [(PAD + inset, SIZE // 2), (SIZE // 2, PAD + inset), (SIZE - PAD - 1 - inset, SIZE // 2)]:
        assert arr[y, x, 3] >= 250, f"squircle not opaque at edge ({x},{y})"
    rgb = arr[:, :, :3].astype(int)
    white = ((rgb > 245).all(axis=2) & (arr[:, :, 3] == 255))
    violet = (
        (abs(rgb[:, :, 0] - 129) < 12)
        & (abs(rgb[:, :, 1] - 140) < 12)
        & (abs(rgb[:, :, 2] - 248) < 12)
    )
    assert int(white.sum()) > 2000, f"white waves missing: {int(white.sum())} px"
    assert int(violet.sum()) > 2000, f"violet active line missing: {int(violet.sum())} px"
    marker = white | violet
    wys, wxs = np.where(marker)
    span_w, span_h = wxs.max() - wxs.min(), wys.max() - wys.min()
    assert 0.69 * BOX < span_w < 0.74 * BOX and 0.45 * BOX < span_h < 0.50 * BOX, (
        f"wave mark proportion off the approved artwork grid: {span_w}x{span_h}"
    )
    cx, cy = (wxs.min() + wxs.max()) / 2, (wys.min() + wys.max()) / 2
    # The mark's ink sits slightly above the box center by design (the top
    # wave peaks higher than the bottom one dips); allow that asymmetry.
    centered_x = abs(cx - SIZE / 2) < 6
    centered_y = abs(cy - SIZE / 2) < 25
    assert centered_x and centered_y, f"wave mark not centered: ({cx},{cy})"
    ys, xs = np.where(arr[:, :, 3] >= 250)
    # The opaque squircle plate must respect the Apple 10% margin grid
    # (the faint baked soft shadow is allowed to spill a few px).
    assert xs.min() >= PAD - 10 and xs.max() <= SIZE - PAD + 10, "icon plate too large for HIG grid"


def main() -> None:
    icon = make_icon()
    self_check(icon)
    targets = sys.argv[1:] or ["Logo.png"]
    for target in targets:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        icon.save(path)
        print(f"written {path}")


if __name__ == "__main__":
    main()
