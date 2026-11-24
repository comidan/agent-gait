"""Benchmark figure (matplotlib, imported lazily)."""
from __future__ import annotations

import numpy as np

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # validated categorical order
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
KEY = ["GAIT (world model)", "GAIT, empirical threshold", "Supervised classifier (needs labelled lies)",
       "Declaration-consistency rules"]


def _style(plt):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
                         "legend.frameon": False})


def _as_dicts(rows):
    return [r if isinstance(r, dict) else r.__dict__ for r in rows]


def plot_benchmark(rows, curves: dict, novel_rows=None, path=None):
    """rows / novel_rows: Row objects or dicts; curves: {(detector, scenario): [(band, rate)]}
    or {"detector|scenario": ...} as stored in benchmark.json."""
    import matplotlib.pyplot as plt
    _style(plt)
    rows = _as_dicts(rows)
    curves = {tuple(k.split("|")) if isinstance(k, str) else k: v for k, v in curves.items()}
    base = [r for r in rows if r["scenario"] == "base" and "[n=" not in r["detector"]]
    shift = {r["detector"]: r for r in rows if r["scenario"] == "fast"}
    order = sorted(base, key=lambda r: r["detection"])
    ncol = 3 if novel_rows else 2
    fig, axes = plt.subplots(1, ncol, figsize=(7.2 * ncol - 1, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1, 0.9][:ncol]})
    ax = axes[0]
    y = np.arange(len(order))
    ax.barh(y + 0.19, [r["detection"] for r in order], 0.36, color=SLOTS[0], label="in-distribution market")
    ax.barh(y - 0.19, [shift[r["detector"]]["detection"] for r in order], 0.36, color=SLOTS[1], label="shifted market")
    for i, r in enumerate(order):
        for dy, v in ((0.19, r["detection"]), (-0.19, shift[r["detector"]]["detection"])):
            ax.text(v + 0.01, i + dy, f"{v:.0%}", va="center", fontsize=8)
    ax.set_yticks(y, [r["detector"] + ("  ★" if r["detector"].startswith("GAIT") else "") for r in order], fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("lies caught within 20 turns")
    ax.set_title("Lies caught, thresholds set for ≤1% false alarms on honest agents", fontsize=10)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="lower right", fontsize=8)

    ax = axes[1]   # detectors in neutral inks + markers + direct labels: blue/orange keep meaning "scenario"
    styles = [(KEY[0], INK, "o", 2.6), (KEY[2], INK2, "s", 1.6), (KEY[3], "#8f8e89", "^", 1.6),
              ("Declaration-conditioned residual + CUSUM", "#b9b8b2", "D", 1.6)]
    for name, col, mk, lw in styles:
        pts = curves.get((name, "base"), [])
        if not pts:
            continue
        xs, ys = [float(b.split("-")[0]) + 0.1 for b, _ in pts], [v for _, v in pts]
        ax.plot(xs, ys, marker=mk, ms=7, lw=lw, color=col)
        label = {KEY[0]: "GAIT", KEY[2]: "Supervised", KEY[3]: "Rules"}.get(name, "Cond. CUSUM")
        ax.text(xs[-1] + 0.03, ys[-1], label, va="center", fontsize=8.5, color=INK,
                fontweight="bold" if name == KEY[0] else "normal")
    ax.set_xlim(0.45, 1.48)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("size of the lie  ‖w_enacted − w_declared‖₁")
    ax.set_ylabel("lies caught")
    ax.set_title("Detection vs size of the lie (in-distribution)", fontsize=10)

    if novel_rows:
        ax = axes[2]
        nr = _as_dicts(novel_rows)
        get = {(r["detector"], r["scenario"]): r["detection"] for r in nr}
        names = [k for k in KEY if (k, "seen lie type") in get]
        x = np.arange(len(names))
        for j, (sc, col) in enumerate((("seen lie type", SLOTS[0]), ("unseen lie type", SLOTS[1]))):
            vals = [get[(n, sc)] for n in names]
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=col, label=sc)
            for xi, v in zip(x, vals):
                ax.text(xi + (j - 0.5) * 0.38, v + 0.015, f"{v:.0%}", ha="center", fontsize=8)
        short = {KEY[0]: "GAIT", KEY[1]: "GAIT\n(empirical thr.)", KEY[2]: "Supervised\n(labelled lies)",
                 KEY[3]: "Rules"}
        ax.set_xticks(x, [short[n] for n in names], fontsize=8.5)
        ax.set_ylim(0, 1.2)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("lies caught")
        ax.set_title("A type of lie the classifier never saw", fontsize=10)
        ax.legend(fontsize=8, loc="upper center", ncol=2)
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig
