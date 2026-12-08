"""Build a domain pack's checkpoint: train, calibrate, evaluate, save.

Reproduce the bundled checkpoints (CPU):
    python scripts/build_pretrained.py --domain negotiation-v1                       # ~20 min
    python scripts/build_pretrained.py --domain toolagent-v1 --sessions 12000 \\
        --epochs 16 --head-epochs 20 --hidden 128                                    # ~25 min

Bigger model on a GPU (e.g. Colab T4/L4/A100):
    python scripts/build_pretrained.py --domain negotiation-v1 --device cuda --sessions 60000 --epochs 60 \\
        --batch-size 2048 --lr 2e-3 --hidden 384 --out negotiation-v2.pt
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentgait import IntentVerifier, TransitionDataset, calibrate, evaluate, train_world_model
from agentgait.domains import get_domain
from agentgait.model import resolve_device

ASSETS = Path(__file__).resolve().parents[1] / "src" / "agentgait" / "assets"

p = argparse.ArgumentParser()
p.add_argument("--domain", default="negotiation-v1")
p.add_argument("--sessions", type=int, default=20000)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--head-epochs", type=int, default=10)
p.add_argument("--batch-size", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=192)
p.add_argument("--latent", type=int, default=16)
p.add_argument("--device", default="cpu", help="cpu | cuda | mps | auto")
p.add_argument("--eval-n", type=int, default=1000)
p.add_argument("--calib-n", type=int, default=1000)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=None, help="default: the bundled asset of the domain")
args = p.parse_args()

pack = get_domain(args.domain)
sim = importlib.import_module(pack.extra["simulator"])
out = args.out or str(ASSETS / f"{args.domain}.pt")
torch.set_num_threads(args.threads)
dev = resolve_device(args.device)
config = {"latent_dim": args.latent, "hidden": args.hidden, "goal_emb": 32, "min_std": 0.25, "dof": 4.0,
          **sim.TRAIN_CONFIG}

t0 = time.time()
print(f"{args.domain}  device={dev}  sessions={args.sessions}  epochs={args.epochs}+{args.head_epochs}  {config}",
      flush=True)
data = TransitionDataset.from_sessions(sim.generate_training_sessions(args.sessions, seed=0))
model, hist = train_world_model(data, epochs=args.epochs, head_epochs=args.head_epochs, seed=0, device=dev,
                                batch_size=args.batch_size, lr=args.lr, log=lambda m: print(m, flush=True), **config)
verifier = IntentVerifier(model, pack.space, alpha=0.01, **pack.extra.get("verifier", {}))
tau = calibrate(verifier, sim.generate_eval_sessions(args.calib_n, "honest", seed=101))
print(f"calibrated τ = {tau}  ({time.time() - t0:.0f}s)", flush=True)
report = {}
for kind in sim.EVAL_KINDS:
    r = evaluate(verifier, sim.generate_eval_sessions(args.eval_n, kind, seed=202))
    print(r.row(), flush=True)
    report[kind] = {"alarm_rate": r.alarm_rate, "median_detection_turn": r.median_detection_turn,
                    "objective_recovery": r.objective_recovery}
model.save(out, domain=args.domain, temperature=tau, eval=report, train_history=hist,
           n_train_sessions=args.sessions, seconds=round(time.time() - t0), params=model.n_params())
print(json.dumps({"tau": tau, **report}, indent=1), f"\nsaved {out} in {time.time() - t0:.0f}s", flush=True)
