"""Draw the GAIT logo into docs/assets/.

The mark is a G walked in steps. The steps follow the path; the last move, in the accent colour, turns in to make
the crossbar: the step that gives the walker away, and the one the letter needs to be read at all.

Strokes only, no fonts, so every file renders the same everywhere. PNGs (README fallback, favicon, social preview)
are rendered with ``rsvg-convert`` when it is installed:

    python scripts/make_logo.py
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"

BLUE, ORANGE = "#2a78d6", "#eb6834"          # the first two slots of the chart palette
BLUE_ON_DARK = "#4a90e2"
INK, INK_ON_DARK = "#16202c", "#e6edf3"
PAPER = "#fcfcfb"

A0, A1 = 50.0, -22.0      # the G's arc, walked counter-clockwise from 1 o'clock round to 4 o'clock
BAR_IN = 0.22             # the crossbar stops this far (in radii) right of the centre


def stepped_g(cx: float, cy: float, r: float, sw: float, blue: str, orange: str, steps: int, gap: float) -> str:
    """The G as ``steps`` equal strokes along the arc, then the crossbar in the accent colour.

    The dash pattern is solved so the first stroke starts on the arc's upper end and the last one finishes on its
    lower end. Round caps add ``sw`` to every stroke, so ``gap`` is the gap you see."""
    def at(deg: float) -> tuple[float, float]:
        a = math.radians(deg)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    (x0, y0), (x1, y1) = at(A0), at(A1)
    length = r * math.radians(360 - (A0 - A1))
    g = gap + sw
    d = (length - (steps - 1) * g) / steps
    arc = f"M{x0:.2f} {y0:.2f} A{r:.2f} {r:.2f} 0 1 0 {x1:.2f} {y1:.2f}"
    bar = f"M{x1:.2f} {cy:.2f} L{cx + BAR_IN * r:.2f} {cy:.2f}"
    return (f'<path d="{arc}" fill="none" stroke="{blue}" stroke-width="{sw:.2f}" stroke-linecap="round" '
            f'stroke-dasharray="{d:.3f} {g:.3f}"/>\n'
            f'  <path d="{bar}" fill="none" stroke="{orange}" stroke-width="{sw:.2f}" stroke-linecap="round"/>')


def mark(blue: str = BLUE, orange: str = ORANGE) -> str:
    """Full mark: eight steps. For anything shown larger than ~48 px."""
    return stepped_g(64, 64, 42, 11.5, blue, orange, steps=8, gap=6.5)


def small_mark(blue: str = BLUE, orange: str = ORANGE) -> str:
    """Five bolder steps that survive 16 px: favicon, docs header."""
    return stepped_g(64, 64, 40, 16, blue, orange, steps=5, gap=10)


CAP, SW = 56.0, 9.5       # wordmark cap height and stroke


def wordmark(blue: str, orange: str, ink: str) -> tuple[str, float, float]:
    """GAIT, with the stepped G as its first letter and monoline A, I, T. Returns (body, width, height)."""
    pad, r = SW, CAP / 2
    cx = cy = pad + r
    base, top = cy + r, cy - r
    x = cx + r + 15.0
    aw, tw, gap = 46.0, 42.0, 17.0
    d = (f"M{x:.2f} {base:.2f} L{x + aw / 2:.2f} {top:.2f} L{x + aw:.2f} {base:.2f} "
         f"M{x + aw * 0.25:.2f} {base - CAP * 0.36:.2f} L{x + aw * 0.75:.2f} {base - CAP * 0.36:.2f} ")
    x += aw + gap
    d += f"M{x:.2f} {top:.2f} L{x:.2f} {base:.2f} "
    x += gap
    d += f"M{x:.2f} {top:.2f} L{x + tw:.2f} {top:.2f} M{x + tw / 2:.2f} {top:.2f} L{x + tw / 2:.2f} {base:.2f}"
    x += tw
    letters = (f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="{SW}" stroke-linecap="round" '
               f'stroke-linejoin="round"/>')
    return stepped_g(cx, cy, r, SW, blue, orange, steps=7, gap=4.8) + "\n  " + letters, x + pad, CAP + 2 * pad


def svg(w: float, h: float, body: str, background: str | None = None) -> str:
    bg = f'<rect width="100%" height="100%" fill="{background}"/>\n  ' if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h:.1f}" width="{w:.0f}" '
            f'height="{h:.0f}" role="img" aria-label="GAIT">\n  <title>GAIT</title>\n  {bg}{body}\n</svg>\n')


def social(width: int = 1280, height: int = 640) -> str:
    """GitHub social preview: the lockup centred on paper."""
    body, w, h = wordmark(BLUE, ORANGE, INK)
    s = 0.62 * width / w
    tx, ty = (width - w * s) / 2, (height - h * s) / 2
    return svg(width, height, f'<g transform="translate({tx:.1f} {ty:.1f}) scale({s:.4f})">\n  {body}\n  </g>', PAPER)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    files = {
        "logo.svg": svg(128, 128, mark()),
        "favicon.svg": svg(128, 128, small_mark()),
        "logo-header.svg": svg(128, 128, small_mark(BLUE_ON_DARK)),
        "social-preview.svg": social(),
    }
    for name, colours in (("logo-light.svg", (BLUE, ORANGE, INK)), ("logo-dark.svg", (BLUE_ON_DARK, ORANGE, INK_ON_DARK))):
        body, w, h = wordmark(*colours)
        files[name] = svg(w, h, body)
    for name, text in files.items():
        (ASSETS / name).write_text(text)
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        print("rsvg-convert not found: wrote the SVGs only")
        return
    for src, out, width in (("logo-light.svg", "logo-light.png", 720), ("logo-dark.svg", "logo-dark.png", 720),
                            ("favicon.svg", "favicon.png", 64), ("social-preview.svg", "social-preview.png", 1280)):
        subprocess.run([rsvg, "-w", str(width), str(ASSETS / src), "-o", str(ASSETS / out)], check=True)
    (ASSETS / "social-preview.svg").unlink()       # the PNG is what GitHub takes
    print("wrote", ", ".join(sorted(p.name for p in ASSETS.glob("logo*")) + ["favicon.svg", "favicon.png",
                                                                          "social-preview.png"]))


if __name__ == "__main__":
    main()
