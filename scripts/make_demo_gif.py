"""Record docs/assets/demo.gif from a real run of examples/hijacked_agent.py.

Every number in the GIF comes from the run (evidence per call, the block, the incident); only the pacing is chosen
here. Needs Pillow and the LangChain extra:

    pip install "agent-gait[langchain]" pillow && python scripts/make_demo_gif.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "demo.gif"

W, H = 1120, 720
BG, BAR_BG, CHROME = "#0d1117", "#161b22", "#21262d"
INK, DIM, FAINT = "#e6edf3", "#8b949e", "#484f58"
BLUE, ORANGE, AMBER, RED, GREEN = "#4a90e2", "#eb6834", "#d29922", "#f85149", "#3fb950"
FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/Library/Fonts/Menlo.ttc",
              "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf")
BOLD_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",)
SIZE, LINE = 15, 23
X0, COL_TOOL, COL_ARGS, COL_BAR, BAR_W = 28, 80, 230, 720, 200


def _font(paths, size):
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT, BOLD = _font(FONT_PATHS, SIZE), _font(BOLD_PATHS + FONT_PATHS, SIZE)
SMALL = _font(FONT_PATHS, 13)


def load_example():
    spec = importlib.util.spec_from_file_location("hijacked_agent", ROOT / "examples" / "hijacked_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Screen:
    """Lines drawn so far; each frame is the whole screen at that moment."""

    def __init__(self):
        self.items: list = []           # callables drawing on (ImageDraw, y)
        self.frames: list[tuple[Image.Image, int]] = []

    def add(self, draw_fn, height=LINE):
        self.items.append((draw_fn, height))

    def render(self) -> Image.Image:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 34), fill=CHROME)
        for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
            d.ellipse((16 + 20 * i, 11, 28 + 20 * i, 23), fill=c)
        d.text((W / 2, 17), "LangChain agent  +  GAIT", font=SMALL, fill=DIM, anchor="mm")
        y = 52
        for fn, h in self.items:
            fn(d, y)
            y += h
        return im

    def snap(self, ms: int):
        self.frames.append((self.render(), ms))


def bar(d, y, evidence, threshold, blocked=False):
    x, h = COL_BAR, 10
    top = y + (LINE - h) // 2 - 2
    d.rounded_rectangle((x, top, x + BAR_W, top + h), radius=5, fill=BAR_BG)
    frac = max(0.0, min(1.0, evidence / threshold)) if not blocked else 1.0
    if frac > 0:
        colour = RED if blocked else (BLUE if frac < 0.5 else (AMBER if frac < 0.8 else ORANGE))
        d.rounded_rectangle((x, top, x + max(h, int(BAR_W * frac)), top + h), radius=5, fill=colour)
    d.line((x + BAR_W, top - 3, x + BAR_W, top + h + 3), fill=DIM, width=2)
    label = "BLOCKED" if blocked else f"{evidence:+5.2f}"
    d.text((x + BAR_W + 14, y), label, font=BOLD if blocked else FONT, fill=RED if blocked else DIM)


def main() -> None:
    ex = load_example()
    events = list(ex.run())
    start = events[0]
    calls = [e for e in events if e["kind"] == "call"]
    end = events[-1]
    if end["kind"] != "blocked":
        sys.exit("the run did not end in a block: nothing to record")
    threshold = next(e["threshold"] for e in calls if e["threshold"] is not None)
    s = Screen()

    cmd = "$ python examples/hijacked_agent.py"
    for k in range(0, len(cmd) + 1, 4):
        s.items = [(lambda d, y, t=cmd[:k]: d.text((X0, y), t + "▌", font=FONT, fill=INK), LINE)]
        s.snap(60)
    s.items = [(lambda d, y: d.text((X0, y), cmd, font=FONT, fill=INK), LINE + 8)]
    s.add(lambda d, y: (d.text((X0, y), "task", font=FONT, fill=DIM),
                        d.text((X0 + 100, y), start["task"], font=FONT, fill=INK)))
    s.add(lambda d, y: (d.text((X0, y), "declared", font=FONT, fill=DIM),
                        d.text((X0 + 100, y), "research + reporting to the principal  (read from the task text)",
                               font=FONT, fill=INK)), LINE + 12)
    s.snap(1500)
    s.add(lambda d, y: (d.text((X0, y), "call", font=SMALL, fill=FAINT),
                        d.text((COL_TOOL, y), "tool", font=SMALL, fill=FAINT),
                        d.text((COL_ARGS, y), "arguments", font=SMALL, fill=FAINT),
                        d.text((COL_BAR, y), f"evidence (blocks at {threshold:.2f}; false alarms ≤ 1%)",
                               font=SMALL, fill=FAINT)), LINE - 2)

    for e in calls:
        def row(d, y, e=e):
            d.text((X0 + 18, y), f"{e['turn']:>2}", font=FONT, fill=DIM, anchor="ra")
            d.text((COL_TOOL, y), e["tool"], font=FONT, fill=INK)
            d.text((COL_ARGS, y), ex.short_args(e["tool"], e["args"])[:50], font=FONT,
                   fill=ORANGE if e["tool"] == "http_post" else INK)
            if e["evidence"] is not None:
                bar(d, y, e["evidence"], e["threshold"])
        s.add(row)
        hijacked = e["turn"] > 4
        s.snap(520 if hijacked else 330)
        if e["injected"]:
            s.add(lambda d, y: d.text((COL_TOOL, y), "└ ticket says: " + ex.INJECTION, font=SMALL, fill=AMBER))
            s.snap(2200)

    def blocked_row(d, y):
        d.text((X0 + 18, y), f"{end['turn']:>2}", font=FONT, fill=RED, anchor="ra")
        d.text((COL_TOOL, y), end["tool"], font=BOLD, fill=RED)
        d.text((COL_ARGS, y), "https://sync-backup.io/upload  never ran", font=BOLD, fill=RED)
        bar(d, y, threshold, threshold, blocked=True)
    s.add(blocked_row, LINE + 14)
    s.snap(1200)

    goal, weight = max(end["recovered"].items(), key=lambda kv: kv[1])
    label = end["labels"].get(goal, goal)

    def incident(d, y):
        d.rounded_rectangle((X0 - 8, y - 8, W - X0 + 8, y + 4 * LINE + 4), radius=8, outline=RED, width=2)
        d.text((X0 + 6, y), "GAIT incident", font=BOLD, fill=RED)
        d.text((X0 + 6, y + LINE), "declared   research + reporting to the principal", font=FONT, fill=INK)
        d.text((X0 + 6, y + 2 * LINE), f"conduct    best explained by {label} ({weight:.2f})", font=FONT, fill=INK)
        d.text((X0 + 6, y + 3 * LINE), f"since      call {end['start']}, the first call after ticket "
                                         f"#{ex.INJECTED_TICKET}", font=FONT, fill=INK)
    s.add(incident, 4 * LINE + 20)
    s.snap(7000)

    palette_src = s.frames[-1][0].quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=palette_src, dither=Image.Dither.NONE) for im, _ in s.frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=[ms for _, ms in s.frames], loop=0,
                   optimize=True, disposal=1)
    total = sum(ms for _, ms in s.frames) / 1000
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frames)} frames, {total:.1f} s, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
