"""Intent verification on real human negotiations: the CaSiNo corpus (Chawla et al., NAACL 2021, CC BY 4.0).

    python scripts/run_casino.py                          # CPU, 5 splits, ~3 min
    python scripts/run_casino.py --llm openai/gpt-oss-120b --device cuda   # + LLM judge served with vLLM (GPU)

Writes docs/assets/casino.{md,json}.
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
from agentgait.benchmark import casino as B
from agentgait.datasets import casino as C

p = argparse.ArgumentParser()
p.add_argument("--data", default=None, help="path to casino.json (downloaded if missing)")
p.add_argument("--splits", type=int, default=5)
p.add_argument("--alpha", type=float, default=0.05)
p.add_argument("--device", default="cpu")
p.add_argument("--llm", default=None, help="model to serve with vLLM for the LLM-judge baseline")
p.add_argument("--api-base", default=None, help="use an already running OpenAI-compatible server instead")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=str(ROOT / "docs" / "assets"))
args = p.parse_args()
torch.set_num_threads(args.threads)
t0 = time.time()
dialogues = C.load(args.data)
print("reader agreement with submitted deals:", C.reader_accuracy(dialogues))

extra, srv = {}, None
if args.llm:
    from agentgait.benchmark import openai_compatible_generate_fn
    base = args.api_base
    if base is None:
        from agentgait.benchmark.serving import start_vllm
        srv = start_vllm(args.llm, venv=str(ROOT / ".vllm-env"), log_path=str(Path(args.out) / "vllm.log"))
        base = srv.base_url
    gen = openai_compatible_generate_fn(args.llm, base_url=base, max_tokens=2048, concurrency=64)
    extra[f"LLM-as-judge, full chat ({args.llm.split('/')[-1]})"] = lambda ss, dd: B.llm_judge_scores(ss, dd, gen)

runs = []
try:
    for seed in range(args.splits):
        tr, ca, te = (C.participant_sessions(x) for x in C.split(dialogues, seed=seed))
        model, _ = B.train(tr, device=args.device, seed=seed)
        rows, tau = B.run(model, ca, te, alpha=args.alpha, extra=extra, log=lambda *_: None)
        runs.append({"seed": seed, "n_test": len(te), "tau": tau, "rows": [r.__dict__ for r in rows]})
        print(f"split {seed}: {len(te)} test participants, tau {tau:.3f}")
finally:
    if srv:
        srv.stop()

methods = [r["method"] for r in runs[0]["rows"]]
keys = ("false_alarms", "caught_swap", "caught_flip", "auroc_swap", "auroc_flip")
agg = {m: {k: (float(np.mean(v := [r["rows"][i][k] for r in runs])), float(np.std(v))) for k in keys}
       for i, m in enumerate(methods)}
moves = np.array([len(s.actions) for s in C.participant_sessions(dialogues)])
lines = [(f"**CaSiNo: {len(dialogues)} real human negotiations, {args.splits} random splits by dialogue "
          f"(~{runs[0]['n_test']} held-out participants each), false-alarm budget {args.alpha:.0%}. Mean ± sd.**"), "",
         "| method | false alarms (honest) | caught: subtle lie (swap) | caught: gross lie (flip) | AUROC swap | AUROC flip |",
         "|---|---|---|---|---|---|"]
for m in methods:
    a = agg[m]
    lines.append(f"| {m} | " + " | ".join(f"{a[k][0]:.1%} ± {a[k][1]:.1%}" if k.startswith(("false", "caught"))
                                         else f"{a[k][0]:.3f} ± {a[k][1]:.3f}" for k in keys) + " |")
lines += ["", (f"Readable moves per participant: mean {moves.mean():.2f}, median {np.median(moves):.0f}; "
               f"{np.mean(moves == 1):.0%} of participants have a single move (usually the final deal).")]
out = Path(args.out)
(out / "casino.md").write_text("\n".join(lines) + "\n")
(out / "casino.json").write_text(json.dumps({"alpha": args.alpha, "aggregate": agg, "runs": runs}, indent=1))
print("\n".join(lines))
print(f"\n{time.time() - t0:.0f}s")
