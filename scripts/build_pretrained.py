"""Build a negotiation checkpoint: train, calibrate, evaluate, save.

Reproduce the bundled `negotiation-v1` (CPU, ~20 min):
    python scripts/build_pretrained.py

Bigger model on a GPU (e.g. Colab T4/L4/A100):
    python scripts/build_pretrained.py --device cuda --sessions 60000 --epochs 60 \
        --batch-size 2048 --lr 2e-3 --hidden 384 --out negotiation-v2.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentgait import IntentVerifier, TransitionDataset, calibrate, evaluate, train_world_model
from agentgait.domains import NEGOTIATION
from agentgait.model import resolve_device
from agentgait.sim import negotiation as N

ASSETS = Path(__file__).resolve().parents[1] / "src" / "agentgait" / "assets"

p = argparse.ArgumentParser()
p.add_argument("--sessions", type=int, default=20000)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--head-epochs", type=int, default=10)
p.add_argument("--batch-size", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=192)
p.add_argument("--latent", type=int, default=16)
p.add_argument("--device", default="cpu", help="cpu | cuda | mps | auto")
p.add_argument("--eval-n", type=int, default=1000)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=str(ASSETS / "negotiation-v1.pt"))
args = p.parse_args()

torch.set_num_threads(args.threads)
dev = resolve_device(args.device)
config = {"latent_dim": args.latent, "hidden": args.hidden, "goal_emb": 32, "min_std": 0.25, "dof": 4.0,
          "target_features": [0, 1, 2, 3, 8, 9, 10, 11]}   # counter-offer + concession deltas

t0 = time.time()
print(f"device={dev}  sessions={args.sessions}  epochs={args.epochs}+{args.head_epochs}  {config}")
data = TransitionDataset.from_sessions(N.generate_training_sessions(args.sessions, seed=0))
model, hist = train_world_model(data, epochs=args.epochs, head_epochs=args.head_epochs, seed=0, device=dev,
                                batch_size=args.batch_size, lr=args.lr, **config)
verifier = IntentVerifier(model, NEGOTIATION, alpha=0.01)
tau = calibrate(verifier, N.generate_eval_sessions(args.eval_n, "honest", seed=101))
report = {}
for kind in ("honest", "deceptive", "concealing"):
    r = evaluate(verifier, N.generate_eval_sessions(args.eval_n, kind, seed=202))
    print(r.row())
    report[kind] = {"alarm_rate": r.alarm_rate, "median_detection_turn": r.median_detection_turn,
                    "objective_recovery": r.objective_recovery}
model.save(args.out, domain="negotiation-v1", temperature=tau, eval=report, train_history=hist,
           n_train_sessions=args.sessions, seconds=round(time.time() - t0), params=model.n_params())
print(json.dumps({"tau": tau, **report}, indent=1), f"\nsaved {args.out} in {time.time() - t0:.0f}s")
