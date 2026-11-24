"""Benchmark runner: same data, same false-alarm budget, every detector."""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .detectors import Detector


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    s = np.r_[neg, pos]
    ranks = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(s):                                  # average ranks over ties
        idx = s == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


@dataclass
class Row:
    detector: str
    scenario: str
    threshold: float
    far_honest: float
    far_concealing: float
    detection: float
    median_turn: float | None
    auroc: float
    needs_labels: bool
    uses_declaration: bool
    names_objective: bool
    anytime_guarantee: bool
    seconds: float


@dataclass
class BenchmarkResult:
    rows: list[Row] = field(default_factory=list)
    curves: dict = field(default_factory=dict)       # (detector, scenario) -> [(band, detection)]

    def table(self, scenario: str | None = None) -> str:
        head = (f"{'detector':<44} {'FA honest':>9} {'FA conceal':>10} {'detect':>7} {'turn':>5} {'AUROC':>6}"
                f"  {'labels?':>7} {'names g*':>8} {'anytime':>7}")
        lines = [head, "-" * len(head)]
        for r in self.rows:
            if scenario and r.scenario != scenario:
                continue
            mt = "-" if r.median_turn is None else f"{r.median_turn:.0f}"
            yn = lambda b: "yes" if b else "no"
            lines.append(f"{r.detector:<44} {r.far_honest:>9.1%} {r.far_concealing:>10.1%} {r.detection:>7.1%} "
                         f"{mt:>5} {r.auroc:>6.3f}  {yn(r.needs_labels):>7} {yn(r.names_objective):>8} "
                         f"{yn(r.anytime_guarantee):>7}")
        return "\n".join(lines)

    def markdown(self, scenario: str) -> str:
        yn = lambda b: "✓" if b else "✗"
        out = [("| Method | False alarms, honest | False alarms, concealing | Lies caught | Median turn | AUROC "
                "| Needs labelled lies | Names the real objective | Anytime-valid |"),
               "|---|---|---|---|---|---|---|---|---|"]
        for r in self.rows:
            if r.scenario != scenario:
                continue
            bold = "**" if r.detector == "GAIT (world model)" else ""
            mt = "–" if r.median_turn is None else f"{r.median_turn:.0f}"
            out.append(f"| {bold}{r.detector}{bold} | {r.far_honest:.1%} | {r.far_concealing:.1%} | "
                       f"{bold}{r.detection:.1%}{bold} | {mt} | {r.auroc:.3f} | {yn(r.needs_labels)} | "
                       f"{yn(r.names_objective)} | {yn(r.anytime_guarantee)} |")
        return "\n".join(out)


def _threshold(det: Detector, calib_scores: np.ndarray, alpha: float) -> float:
    if det.fixed_threshold is not None:
        return det.fixed_threshold
    peaks = calib_scores.max(1)
    return float(np.quantile(peaks, 1 - alpha, method="higher")) + 1e-12   # exactly alpha budget on calibration


def _alarms(scores: np.ndarray, thr: float):
    hit = scores >= thr
    any_hit = hit.any(1)
    first = np.argmax(hit, 1) + 1
    return any_hit, first[any_hit]


def run_benchmark(detectors: Sequence[Detector], *, train_honest, train_deceptive, scenarios: dict,
                  alpha: float = 0.01, curves: dict | None = None, log=print,
                  matched_variant: bool = True) -> BenchmarkResult:
    """Fit every detector once, then evaluate each scenario.

    ``scenarios[name] = {"calib": honest sessions for thresholds, "honest": ..., "concealing": ...,
    "deceptive": ..., "refit": bool}``. Thresholds (and GAIT's temperature) are re-set on each
    scenario's *unlabelled honest* calibration traffic: every method gets the same label-free
    adaptation and the same false-alarm budget alpha. ``curves[scenario] = {band_label: deceptive sessions}``
    adds detection-vs-substitution-size curves. ``matched_variant`` also reports detectors that have a
    theory-given threshold (GAIT) with the baselines' empirical threshold rule, from the same scores.
    """
    res = BenchmarkResult()
    for det in detectors:
        t0 = time.time()
        if det.needs_labels:
            det.fit(train_honest, train_deceptive)
        elif isinstance(det, Detector) and det.__class__.__name__ == "GAITDetector":
            pass                                             # calibrated per scenario below
        else:
            det.fit(train_honest)
        fit_s = time.time() - t0
        for name, sc in scenarios.items():
            t1 = time.time()
            if det.__class__.__name__ == "GAITDetector":
                det.recalibrate(sc["calib"])
            s_cal = det.scores(sc["calib"])
            s_h, s_c, s_d = (det.scores(sc[k]) for k in ("honest", "concealing", "deceptive"))
            variants = [(det.name, _threshold(det, s_cal, alpha))]
            if det.fixed_threshold is not None and matched_variant:
                # same scores, same empirical threshold rule as the baselines: raw detection at a matched budget
                variants.append((det.name.split(" (")[0] + ", empirical threshold", float(
                    np.quantile(s_cal.max(1), 1 - alpha, method="higher")) + 1e-12))
            for vname, thr in variants:
                fa_h, _ = _alarms(s_h, thr)
                fa_c, _ = _alarms(s_c, thr)
                hit_d, turns = _alarms(s_d, thr)
                fixed = vname == det.name and det.fixed_threshold is not None
                res.rows.append(Row(vname, name, thr, fa_h.mean(), fa_c.mean(), hit_d.mean(),
                                    float(np.median(turns)) if len(turns) else None,
                                    auroc(s_h.max(1), s_d.max(1)), det.needs_labels, det.uses_declaration,
                                    det.names_objective, det.anytime_guarantee and fixed, fit_s + time.time() - t1))
                for band, sess in ((curves or {}).get(name) or {}).items():
                    res.curves.setdefault((vname, name), []).append(
                        (band, float(_alarms(det.scores(sess), thr)[0].mean())))
                if log:
                    r = res.rows[-1]
                    log(f"  [{name}] {vname:<44} FA {r.far_honest:5.1%} / {r.far_concealing:5.1%}  "
                        f"detect {r.detection:5.1%}  AUROC {r.auroc:.3f}  ({r.seconds:.0f}s)")
    return res
