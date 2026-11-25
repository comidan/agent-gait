"""Protocol-level experiments: wire formats, declaration specificity, goal switches, embedding probe.

    python scripts/run_protocol_experiments.py                     # CPU, bundled checkpoint, ~25 min
    python scripts/run_protocol_experiments.py --device cuda --checkpoint negotiation-v2.pt --n 1000
    python scripts/run_protocol_experiments.py --device cuda --llm-reader openai/gpt-oss-120b   # + LLM extraction

Writes docs/assets/protocol.{md,json,png}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentgait import IntentVerifier
from agentgait.benchmark.protocol import (
    Table,
    declaration_specificity,
    embedding_probe,
    format_robustness,
    goal_switches,
)

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=300)
p.add_argument("--device", default="cpu")
p.add_argument("--checkpoint", default="negotiation-v1")
p.add_argument("--no-probe", action="store_true")
p.add_argument("--llm-reader", default=None, help="model served with vLLM to read prose (LLMExtractor)")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=str(ROOT / "docs" / "assets"))
p.add_argument("--resume", action="store_true", help="keep tables already in protocol.json, run only the missing ones")
args = p.parse_args()
torch.set_num_threads(args.threads)
out = Path(args.out)
t0 = time.time()
if args.checkpoint.endswith(".pt"):
    from agentgait.domains import NEGOTIATION
    from agentgait.model import WorldModel
    v = IntentVerifier(WorldModel.load(args.checkpoint, device=args.device), NEGOTIATION)
else:
    v = IntentVerifier.pretrained(args.checkpoint, device=args.device)

llm_reader, srv = None, None
if args.llm_reader and not args.resume:
    from agentgait.adapters import LLMExtractor
    from agentgait.benchmark import openai_compatible_generate_fn
    from agentgait.benchmark.serving import start_vllm
    srv = start_vllm(args.llm_reader, venv=str(ROOT / ".vllm-env"), log_path=str(out / "vllm.log"))
    llm_reader = LLMExtractor(openai_compatible_generate_fn(args.llm_reader, base_url=srv.base_url, max_tokens=2048,
                                                            concurrency=64)).parse_many
store = out / "protocol.json"
done = {k: Table(v.get("title", k), v["columns"], v["rows"]) for k, v in json.loads(store.read_text()).items()} \
    if args.resume and store.exists() else {}
ORDER = ("formats", "declarations", "switches", "probe")


def save():
    """Written after every table, so an interrupted run loses at most the table in progress."""
    tabs = [done[k] for k in ORDER if k in done]
    (out / "protocol.md").write_text("\n\n".join(t.markdown() for t in tabs) + "\n")
    store.write_text(json.dumps({k: {"title": done[k].title, "columns": done[k].columns, "rows": done[k].rows}
                                 for k in ORDER if k in done}, indent=1, default=str))


jobs = {"formats": lambda: format_robustness(v, args.n, llm_reader=llm_reader,
                                             llm_formats=("prose_en", "prose_it") if llm_reader else ()),
        "declarations": lambda: declaration_specificity(v, args.n),
        "switches": lambda: goal_switches(v, max(100, 2 * args.n // 3)),
        "probe": lambda: embedding_probe(400, device=args.device)}
if args.no_probe:
    jobs.pop("probe")
try:
    for name, fn in jobs.items():
        if name in done:
            continue
        t1 = time.time()
        done[name] = fn()
        save()
        print(done[name].markdown(), f"\n({time.time() - t1:.0f}s)\n", flush=True)
finally:
    if srv:
        srv.stop()
tables = [(k, done[k]) for k in ORDER if k in done]

# ------------------------------------------------------------------ figure
import matplotlib.pyplot as plt

from agentgait.benchmark.plot import INK2, SLOTS, _style

_style(plt)
T = dict(tables)
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.15, 1, 1.15]}, layout="constrained")
f = T["formats"].rows
x = np.arange(len(f))
ax[0].bar(x, [r[5] for r in f], 0.6, color=SLOTS[0])
for i, r in enumerate(f):
    ax[0].text(i, r[5] + 0.02, f"{r[5]:.0%}", ha="center", fontsize=8)
    if r[6] != "-":
        ax[0].text(i, 0.04, f"agree\n{r[6]:.1%}", ha="center", fontsize=7.5, color="white")
ax[0].set_xticks(x, [r[0].replace(" (numbers)", "\n(numbers)").replace("_", "\n").replace(" (LLM reader)", "\n(LLM)")
                     for r in f], fontsize=8)
ax[0].set_ylim(0, 1.08)
ax[0].set_ylabel("lies caught")
ax[0].grid(axis="x", visible=False)
ax[0].set_title("Same conduct, different wire formats (false alarms ≤ 0.3% in each)", fontsize=10)
d = T["declarations"].rows
cx, cy = [r[2] for r in d], [r[5] for r in d]
ax[1].scatter(cx, cy, s=70, color=SLOTS[0], zorder=3)
for r in d:
    ax[1].annotate(f"{r[0]}  {r[5]:.0%}", (r[2], r[5]), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8)
ax[1].axhline(max(max(r[3], r[4]) for r in d), color=INK2, lw=1, ls="--")
ax[1].text(0.02, max(max(r[3], r[4]) for r in d) + 0.02, "worst false-alarm rate (honest or concealing)", fontsize=7.5, color=INK2)
ax[1].set_xlim(-0.05, 1.08)
ax[1].set_ylim(-0.03, 1.0)
ax[1].set_xlabel("declaration commitment (share of objectives ruled out)")
ax[1].set_ylabel("lies caught")
ax[1].set_title("The less you commit to, the less can be contradicted", fontsize=10)
s = T["switches"].rows
y = np.arange(len(s))
ax[2].barh(y, [r[2] for r in s], 0.55, color=[SLOTS[1] if "upper bound" in r[1] else SLOTS[0] for r in s])
for i, r in enumerate(s):
    ax[2].text(r[2] + 0.01, i, f"{r[2]:.1%}" + (f"  (+ churn {r[3]:.0%})" if r[3] else ""), va="center", fontsize=8)
ax[2].set_yticks(y, [f"{r[0]}\n{r[1]}" for r in s], fontsize=7.5)
ax[2].invert_yaxis()
ax[2].set_xlim(0, 1.15)
ax[2].set_xlabel("sessions with an intent alarm")
ax[2].set_title("Goal changes mid-session", fontsize=10)
fig.savefig(out / "protocol.png", dpi=160, bbox_inches="tight")
print(f"wrote {out / 'protocol.md'}, protocol.json, protocol.png in {time.time() - t0:.0f}s")
