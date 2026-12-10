"""One world-model network for both structured domains (tool-using agents and negotiation), with domain flags.

Each domain occupies its own slot of the state, action and goal vectors; the encoder, goal embedder and predictor
are shared. ``DomainView`` exposes each domain to the standard ``IntentVerifier``, so calibration and evaluation are
exactly those used for the specialists, on identical sessions.

    python scripts/build_multidomain.py --out multidomain.pt
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from agentgait.calibrate import calibrate, evaluate
from agentgait.domains import get_domain
from agentgait.general import DomainView, Slot
from agentgait.sim import negotiation as neg_sim
from agentgait.sim import toolagent as tool_sim
from agentgait.train import TransitionDataset, train_world_model
from agentgait.verifier import IntentVerifier

TOOL = {"obs": tool_sim.OBS_DIM, "act": tool_sim.ACT_DIM, "goal": len(tool_sim.GOAL_DIMS)}
NEG = {"obs": 13, "act": 4, "goal": 5}
OBS = 2 + TOOL["obs"] + NEG["obs"]
ACT = TOOL["act"] + NEG["act"]
GOAL = TOOL["goal"] + NEG["goal"]
SLOTS = {
    "toolagent": Slot(0, (2, 2 + TOOL["obs"]), (0, TOOL["act"]), (0, TOOL["goal"])),
    "negotiation": Slot(1, (2 + TOOL["obs"], OBS), (TOOL["act"], ACT), (TOOL["goal"], GOAL)),
}


def place(data: TransitionDataset, slot: Slot) -> list[np.ndarray]:
    n = len(data)
    o = np.zeros((n, OBS), np.float32); o2 = np.zeros((n, OBS), np.float32)
    a = np.zeros((n, ACT), np.float32); g = np.zeros((n, GOAL), np.float32); m = np.zeros((n, GOAL), np.float32)
    o[:, slot.flag] = o2[:, slot.flag] = 1.0
    o[:, slot.obs[0]:slot.obs[1]], o2[:, slot.obs[0]:slot.obs[1]] = data.obs, data.next_obs
    a[:, slot.act[0]:slot.act[1]] = data.act
    g[:, slot.goal[0]:slot.goal[1]], m[:, slot.goal[0]:slot.goal[1]] = data.goal, data.mask
    return [o, a, o2, g, m]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="multidomain.pt")
    ap.add_argument("--tool-sessions", type=int, default=12000)
    ap.add_argument("--neg-sessions", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--head-epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--eval-n", type=int, default=300)
    ap.add_argument("--report", default="multidomain_report.json")
    args = ap.parse_args()
    t0 = time.time()
    tool_rows = place(TransitionDataset.from_sessions(tool_sim.generate_training_sessions(args.tool_sessions, seed=0)),
                      SLOTS["toolagent"])
    neg_rows = place(TransitionDataset.from_sessions(neg_sim.generate_training_sessions(args.neg_sessions, seed=0)),
                     SLOTS["negotiation"])
    data = TransitionDataset(*(np.concatenate([tool_rows[i], neg_rows[i]]) for i in range(5)))
    log(f"rows: tool {len(tool_rows[0])}, negotiation {len(neg_rows[0])}")
    target = ([2 + i for i in tool_sim.TRAIN_CONFIG["target_features"]]
              + [2 + TOOL["obs"] + i for i in (0, 1, 2, 3, 8, 9, 10, 11)])
    model, hist = train_world_model(data, epochs=args.epochs, head_epochs=args.head_epochs, seed=0,
                                    log=lambda m: log(m), latent_dim=16, hidden=args.hidden, goal_emb=32,
                                    components=10, target_features=target)
    model.temperature.fill_(1.0)
    log(f"trained {model.n_params()} parameters in {time.time() - t0:.0f}s")

    report, temps = {}, {}
    for name, sim in (("toolagent", tool_sim), ("negotiation", neg_sim)):
        pack = get_domain(f"{name}-v1")
        kw = pack.extra.get("verifier", {})
        cal = sim.generate_eval_sessions(args.eval_n, "honest", seed=101)
        evs = {k: sim.generate_eval_sessions(args.eval_n, k, seed=202) for k in sim.EVAL_KINDS}
        for label, m in (("multidomain", DomainView(model, SLOTS[name])), ("specialist", pack.load_model())):
            v = IntentVerifier(m, pack.space, alpha=0.01, **kw)
            tau = calibrate(v, cal)
            if label == "multidomain":
                temps[name] = float(tau)
            rows = {}
            for k, sess in evs.items():
                r = evaluate(v, sess)
                rows[k] = {"alarm_rate": float(r.alarm_rate), "median_turn": r.median_detection_turn,
                           "objective_recovery": r.objective_recovery}
            report.setdefault(name, {})[label] = {"tau": float(tau), **rows}
            log(name, label, f"τ={tau:.3f}", {k: round(v_["alarm_rate"], 3) for k, v_ in rows.items()})
    model.save(args.out, domain="multidomain-v1", train_history=hist, params=model.n_params(),
               multidomain={"slots": {k: {"flag": s.flag, "obs": list(s.obs), "act": list(s.act), "goal": list(s.goal)}
                                      for k, s in SLOTS.items()}, "temperatures": temps},
               seconds=round(time.time() - t0))
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
