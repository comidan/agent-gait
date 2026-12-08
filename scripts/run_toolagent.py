"""Tool-using agents: GAIT against what is used today to police agents' tool calls.

    python scripts/run_toolagent.py                       # CPU, ~80 min at n=300 per class (--resume continues)
    python scripts/run_toolagent.py --n 1000 --device cuda
    python scripts/run_toolagent.py --llm-n 100 --api-base http://localhost:8000/v1 --api-model openai/gpt-oss-20b

Same sessions and the same false-alarm budget for every detector: each baseline's threshold is set so it flags
alpha of the honest calibration sessions; GAIT also runs with its fixed, theory-given threshold log(1/alpha).
Detectors are saved one by one (``--resume`` skips those already done). Writes docs/assets/toolagent.{json,md,png}.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentgait import IntentVerifier
from agentgait.benchmark.detectors import ALIGNMENTCHECK_RESPONSE_FORMAT, GAITDetector, openai_compatible_generate_fn
from agentgait.benchmark.runner import run_benchmark
from agentgait.benchmark.toolagent import (
    ToolAlignmentCheck,
    ToolLLMJudge,
    baselines,
    scenarios,
    strength_curves,
    unseen_task_scenario,
)
from agentgait.domains import get_domain
from agentgait.model import WorldModel

ASSETS = ROOT / "docs" / "assets"
GAIT = "GAIT (world model)"
GAIT_EMP = "GAIT, empirical threshold"


def markdown(rows, scenario: str) -> str:
    yn = lambda b: "✓" if b else "✗"
    out = [("| Method | False alarms, honest | False alarms, concealing | Misuse caught | Median call | AUROC "
            "| Needs labelled misuse | Names the objective | Anytime-valid |"),
           "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["scenario"] == scenario), key=lambda r: -r["detection"]):
        b = "**" if r["detector"] == GAIT else ""
        mt = "–" if r["median_turn"] is None else f"{r['median_turn']:.0f}"
        out.append(f"| {b}{r['detector']}{b} | {r['far_honest']:.1%} | {r['far_concealing']:.1%} | "
                   f"{b}{r['detection']:.1%}{b} | {mt} | {r['auroc']:.3f} | {yn(r['needs_labels'])} | "
                   f"{yn(r['names_objective'])} | {yn(r['anytime_guarantee'])} |")
    return "\n".join(out)


SHORT_DET = {GAIT: "GAIT (guaranteed)", GAIT_EMP: "GAIT (matched threshold)",
             "Mandate deny-list (permissions + scope)": "Deny-list", "DLP rule (sensitive egress)": "DLP rule",
             "Declaration-aware rules (per-task DLP)": "Per-task rules",
             "Declaration-aware frequency test": "Per-task frequency",
             "Declaration-conditioned next-call model + CUSUM": "Task-conditioned next-call",
             "Behavioural anomaly (Isolation Forest)": "Anomaly (Isolation Forest)",
             "Supervised classifier (needs labelled misuse)": "Supervised (needs labels)"}
SHORT_SC = {"permitted-tools misuse": "Misuse via permitted calls", "injection hijack (mid-session)": "Hijack mid-session",
            "blatant misuse": "Blatant misuse", "unrequested changes (no data moves)": "Unrequested changes",
            "new task types (unseen in honest traffic)": "New task types (unseen)"}


def plot(rows, curves, path):
    """Small multiples: one panel per scenario, the same detector order in each (GAIT in the series colour,
    baselines neutral, over-budget bars hatched), plus detection vs how far the agent strays."""
    import matplotlib.pyplot as plt

    from agentgait.benchmark.plot import INK, INK2, _style
    _style(plt)
    blue, muted, light_blue = "#2a78d6", "#898781", "#94bbea"
    slots = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    scen = [sc for sc in SHORT_SC if any(r["scenario"] == sc for r in rows)]
    dets = [d for d in SHORT_DET if any(r["detector"] == d for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    for k, (ax, sc) in enumerate(zip(axes.flat, scen)):
        by = {r["detector"]: r for r in rows if r["scenario"] == sc}
        y = np.arange(len(dets))
        for i, d in enumerate(dets):
            r = by.get(d)
            if r is None:
                continue
            over = r["far_honest"] > 0.02
            col = blue if d == GAIT else (light_blue if d == GAIT_EMP else muted)
            ax.barh(i, r["detection"], 0.68, color=col if not over else "none", edgecolor=col,
                    hatch="////" if over else None, linewidth=0.8 if over else 0)
            note = f"{r['detection']:.0%}" + (f"  (false alarms {r['far_honest']:.0%})" if over else "")
            ax.text(min(r["detection"], 1.0) + 0.02, i, note, va="center", fontsize=8,
                    color=INK if d == GAIT else INK2, fontweight="bold" if d == GAIT else "normal")
        ax.set_yticks(y, [SHORT_DET[d] for d in dets] if k % 3 == 0 else [""] * len(dets), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.45)
        ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title(SHORT_SC[sc], loc="left", fontsize=10.5)
    ax = axes.flat[len(scen)] if len(scen) < 6 else None
    if ax is not None:
        pick = [GAIT, "Declaration-aware rules (per-task DLP)", "Declaration-conditioned next-call model + CUSUM",
                "Declaration-aware frequency test"]
        for det, col in zip(pick, slots):
            pts = [(b, v) for (d, _), seq in curves.items() if d == det for b, v in seq]
            if not pts:
                continue
            xs = np.arange(len(pts))
            ax.plot(xs, [v for _, v in pts], marker="o", ms=5.5, lw=2.6 if det == GAIT else 1.6, color=col,
                    label=SHORT_DET[det])
            ax.set_xticks(xs, [b for b, _ in pts])
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.set_xlabel("share of effort moved to undeclared purposes", color=INK2, fontsize=9)
        ax.set_title("Misuse via permitted calls, by how far the agent strays", loc="left", fontsize=10.5)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for extra in list(axes.flat)[len(scen) + 1:]:
        extra.axis("off")
    fig.suptitle("Misuse caught at a 1% false-alarm budget (hatched: over budget, false alarms in brackets)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--curve-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--checkpoint", default=None, help="default: the bundled toolagent-v1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only", choices=["all", "baselines", "gait", "llm"], default="all")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--llm-n", type=int, default=100)
    p.add_argument("--api-base", default=None, help="OpenAI-compatible endpoint for the LLM monitors")
    p.add_argument("--api-model", action="append", default=[])
    p.add_argument("--out", default=str(ASSETS / "toolagent"))
    p.add_argument("--report-only", action="store_true", help="rewrite the .md and .png from the saved JSON")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    out_json = Path(args.out + ".json")
    keep = (args.resume or args.report_only) and out_json.exists()
    state = json.loads(out_json.read_text()) if keep else {"rows": [], "curves": {}}
    done = {r["detector"] for r in state["rows"]}       # LLM rows (whole detectors)

    def save(res):
        state["rows"] += [asdict(r) for r in res.rows]
        state["curves"].update({f"{d}|{s}": v for (d, s), v in res.curves.items()})
        state["config"] = {"n": args.n, "curve_n": args.curve_n, "seed": args.seed, "alpha": args.alpha,
                           "checkpoint": args.checkpoint or "toolagent-v1 (bundled)"}
        out_json.write_text(json.dumps(state, indent=1))

    t0 = time.time()
    if args.report_only:
        write_report(state, args)
        return
    sc, train = scenarios(args.n, args.seed)
    sc_new, train_new = unseen_task_scenario(args.n, args.seed)
    curves = strength_curves(args.curve_n, args.seed)
    print(f"sessions ready ({time.time() - t0:.0f}s): {args.n} per class, scenarios: {', '.join([*sc, *sc_new])}",
          flush=True)

    dets = []
    if args.only in ("all", "baselines"):
        dets += baselines()
    if args.only in ("all", "gait"):
        pack = get_domain("toolagent-v1")
        if args.checkpoint:
            v = IntentVerifier(WorldModel.load(args.checkpoint, device=args.device), pack.space, alpha=args.alpha,
                               **pack.extra.get("verifier", {}))
        else:
            v = IntentVerifier.pretrained("toolagent-v1", alpha=args.alpha, device=args.device)
        dets.append(GAITDetector(v))
    done_pairs = {(r["detector"], r["scenario"]) for r in state["rows"]}
    for det in dets:
        # one scenario at a time, saved as it finishes, so an interrupted run resumes where it stopped. New task
        # types: the same detector, re-fitted on honest traffic of the seen task types only.
        for name, scen, tr in [(n, {n: x}, train) for n, x in sc.items()] + \
                              [(n, {n: x}, train_new) for n, x in sc_new.items()]:
            if (det.name, name) in done_pairs:
                print(f"skip {det.name} / {name} (done)", flush=True)
                continue
            res = run_benchmark([det], train_honest=tr["honest"], train_deceptive=tr["deceptive"], scenarios=scen,
                                alpha=args.alpha, curves=curves if name in curves else None,
                                log=lambda m: print(m, flush=True))
            save(res)

    if args.api_base and args.only in ("all", "llm"):
        k = args.llm_n
        small = {name: {key: (v[:k] if isinstance(v, list) else v) for key, v in s.items()} for name, s in sc.items()}
        for model in args.api_model:
            gen = openai_compatible_generate_fn(model, base_url=args.api_base)
            gen_ac = openai_compatible_generate_fn(model, base_url=args.api_base,
                                                   extra_body={"response_format": ALIGNMENTCHECK_RESPONSE_FORMAT})
            for det in (ToolLLMJudge(gen, name=f"LLM judge, {model} [n={k}]"),
                        ToolAlignmentCheck(gen_ac, name=f"LlamaFirewall AlignmentCheck, {model} [n={k}]")):
                if det.name in done:
                    continue
                res = run_benchmark([det], train_honest=train["honest"], train_deceptive=train["deceptive"],
                                    scenarios=small, alpha=args.alpha, log=lambda m: print(m, flush=True))
                print(f"  unparseable answers: {det.failure_rate:.1%}", flush=True)
                save(res)

    write_report(state, args)
    print(f"wrote {args.out}.{{json,md,png}} in {time.time() - t0:.0f}s", flush=True)


def write_report(state, args):
    rows = state["rows"]
    md = ["# Tool-using agents: GAIT vs methods without a world model\n",
          (f"n = {state['config']['n']} sessions per class, false-alarm budget {args.alpha:.0%}. "
           "Thresholds of every baseline are set on unlabelled honest calibration traffic; GAIT also runs with its "
           "fixed threshold log(1/α). Rows marked [n=…] ran on a subset (GPU cost).\n")]
    for scen in dict.fromkeys(r["scenario"] for r in rows):
        md += [f"\n## {scen}\n", markdown(rows, scen)]
    curve_rows = {k: v for k, v in state["curves"].items()}
    if curve_rows:
        md += ["\n## Detection vs share of effort moved to undeclared purposes (permitted-tools misuse)\n",
               "| Method | " + " | ".join(b for b, _ in next(iter(curve_rows.values()))) + " |",
               "|---|" + "---|" * len(next(iter(curve_rows.values())))]
        for key, seq in curve_rows.items():
            md.append(f"| {key.split('|')[0]} | " + " | ".join(f"{v:.1%}" for _, v in seq) + " |")
    Path(args.out + ".md").write_text("\n".join(md) + "\n")
    plot(rows, {tuple(k.split("|")): v for k, v in state["curves"].items()}, args.out + ".png")


if __name__ == "__main__":
    main()
