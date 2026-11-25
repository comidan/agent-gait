"""GAIT on the public ANAC / GENIUS negotiation scenarios, with standard NegMAS strategies (long sessions).

    pip install negmas                      # GPL-2.0+, optional dependency used only for this benchmark
    python scripts/run_anac.py              # 4 scenarios, CPU, ~40 min; resumes from docs/assets/anac.json
    python scripts/run_anac.py --scenarios itex-cypress --n-train 600 --n-test 100    # quick look, ~2 min

Writes docs/assets/anac.{md,json}.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentgait.benchmark import anac as AB
from agentgait.sim import anac as A

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="*", default=list(A.SCENARIOS))
    p.add_argument("--templates", default=None, help="GENIUS templates folder (fetched from the NegMAS repo if omitted)")
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-cal", type=int, default=300)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fresh", action="store_true", help="ignore saved results")
    p.add_argument("--out", default=str(ROOT / "docs" / "assets"))
    args = p.parse_args()
    torch.set_num_threads(max(1, args.workers))
    root = args.templates or str(A.fetch_scenarios())
    store = Path(args.out) / "anac.json"
    saved = {} if args.fresh or not store.exists() else json.loads(store.read_text()).get("scenarios", {})
    results = {k: ([AB.Row(**r) for r in v["rows"]], v["info"]) for k, v in saved.items()}
    for name in args.scenarios:
        if name in results:
            print(f"[{name}] already done")
            continue
        t0 = time.time()
        rows, info = AB.run_domain(name, root, args.n_train, args.n_cal, args.n_test, args.alpha, args.device,
                                   args.workers, args.epochs)
        info["seconds"] = round(time.time() - t0)
        results[name] = (rows, info)
        store.write_text(json.dumps({"alpha": args.alpha, "scenarios": {
            k: {"rows": [asdict(r) for r in rs], "info": inf} for k, (rs, inf) in results.items()}}, indent=1))
        (Path(args.out) / "anac.md").write_text(AB.markdown(results, args.alpha))
        print(f"[{name}] done in {info['seconds']}s", flush=True)
    print(AB.markdown(results, args.alpha))
