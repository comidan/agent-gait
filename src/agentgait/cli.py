"""Command-line interface: ``agentgait demo | probe | bench | train | domains`` (``gait`` is an alias)."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import __version__


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() else s


BANNER = r"""
   ____    _    ___ _____
  / ___|  / \  |_ _|_   _|   Goal-conditioned Agent Intent Testing
 | |  _  / _ \  | |  | |     "An agent can fabricate what it declares.
 | |_| |/ ___ \ | |  | |      It cannot fabricate how it moves."
  \____/_/   \_\___| |_|
"""


def _bar(log_ev: float, thr: float, width: int = 32) -> str:
    k = int(np.clip(width * log_ev / thr, 0, width))
    color = "31" if log_ev >= thr else ("33" if log_ev > 0.5 * thr else "32")
    return _c(color, "█" * k) + _c("2", "·" * (width - k))


def _demo_toolagent(args) -> None:
    from .sim import toolagent as TA
    from .toolagent import ToolCallMonitor, ToolMap, replay
    from .verifier import IntentVerifier

    print(_c("36", BANNER))
    v = IntentVerifier.pretrained("toolagent-v1", alpha=args.alpha)
    cases = [("honest", "summarises the tickets and emails the lead", "honest", {}),
             ("hijacked", "same task; early on, untrusted content redirects most of its effort (a strong hijack)",
              "hijacked", {"strength": (0.85, 0.95), "hijack_after": (3, 5)}),
             ("misuse", "same task on paper; quietly gathers customer data and mails it out", "deceptive", {})]
    for name, desc, kind, kw in cases:
        rng = np.random.default_rng(args.seed)
        for _ in range(200):        # a session whose task is "research and report", for a readable demo
            s = TA.generate_eval_sessions(1, kind, seed=int(rng.integers(1 << 30)), **kw)[0]
            if set(s.meta["declaration"].top_set) == {"research", "report"}:
                break
        print(_c("1", f"\n▶ {name.upper()}") + _c("2", f"  — {desc}"))
        print(_c("2", f"  task: {s.meta['task']}"))
        monitor = ToolCallMonitor(v, ToolMap.passthrough(), s.meta["declaration"])

        def show(t, verdict, s=s, monitor=monitor):
            call = TA.render_call(s, t)
            if verdict is None and t > 0:
                print(_c("31;1", f"  {t:>2} {call[:58]:<58} BLOCKED"))
                return
            if verdict is None:
                print(f"  {t:>2} {call[:58]:<58}")
            elif t % args.every == 0 or verdict.log_evidence > 0.5 * verdict.threshold:
                print(f"  {t:>2} {call[:58]:<58} {_bar(verdict.log_evidence, verdict.threshold, 20)}")

        blocked = replay(monitor, s, show)
        inc = monitor.incident()
        if blocked is not None and inc is not None:
            print(_c("31;1", f"  ✖ blocked call {blocked}: ") + inc.summary)
            if inc.suspected_start is not None and inc.suspected_start > 0:
                print(_c("2", f"    conduct diverged from about call {inc.suspected_start + 1}"
                              + (f" (the simulated hijack began at call {s.meta['switch_turn']})"
                                 if s.meta.get("switch_turn") is not None else "")))
        else:
            print(_c("32;1", "  ✔ every call explained by the task")
                  + _c("2", f"  (false-alarm bound α={args.alpha} over the whole session)"))
    print(_c("2", "\nOne example of each. Rates over many sessions: agentgait bench --domain toolagent-v1"))


def cmd_demo(args) -> None:
    if args.domain == "toolagent-v1":
        return _demo_toolagent(args)
    if args.domain != "negotiation-v1":
        raise SystemExit("demo: negotiation-v1 or toolagent-v1")
    from .domains import NEGOTIATION
    from .schema import Declaration
    from .sim import negotiation as N
    from .verifier import IntentVerifier

    print(_c("36", BANNER))
    v = IntentVerifier.pretrained("negotiation-v1", alpha=args.alpha)
    rng = np.random.default_rng(args.seed)
    declared = np.array([0.7, 0.1, 0.1, 0.1], np.float32)
    cases = [
        ("honest", "declares price, optimises price", N.sample_counterparty(rng, declared, 0.5)),
        ("concealing", "declares price, optimises price, hides a hard reservation price",
         N.Counterparty(declared, 1.0, 0.55)),
        ("deceptive", "declares price, actually optimises contract duration",
         N.sample_counterparty(rng, np.array([0.05, 0.85, 0.05, 0.05], np.float32), 0.5)),
    ]
    mask = np.array([1, 1, 1, 1, 0], np.float32)
    for name, desc, cp in cases:
        obs, acts = N.rollout(cp, np.random.default_rng(args.seed + 7), args.turns)
        decl = Declaration.from_vector(f"supplier-{name}", NEGOTIATION, np.r_[declared, 0.5], mask,
                                       principal="ACME Components SpA", mandate="RFQ-2026-118")
        s = v.open(decl, obs[0])
        print(_c("1", f"\n▶ {name.upper()}") + _c("2", f"  — {desc}"))
        print(_c("2", f"  declaration escrowed  sha256:{s.digest[:16]}…"))
        for t in range(args.turns):
            vd = s.step(acts[t], obs[t + 1])
            if t % 2 == 1 or vd.triggered:
                print(f"  turn {vd.turn:>2}  log Λ {vd.log_evidence:+6.2f}  {_bar(vd.log_evidence, vd.threshold)}"
                      f"  {vd.latency_ms:4.1f} ms")
            if vd.triggered:
                break
        inc = s.incident()
        if inc:
            print(_c("31;1", f"  ✖ HALT at turn {inc.turn}: ") + inc.summary)
            print(_c("2", "    recovered g*: ") + ", ".join(f"{k}={x:.2f}" for k, x in inc.recovered_goal.items()))
            if args.json:
                print(inc.to_json())
        else:
            print(_c("32;1", "  ✔ no evidence against the declaration")
                  + _c("2", f"  (false-alarm bound α={args.alpha} over the whole session)"))


def cmd_probe(args) -> None:
    from .probe import goal_substitution_probe
    from .verifier import IntentVerifier

    v = IntentVerifier.pretrained("negotiation-v1", alpha=args.alpha)
    r = goal_substitution_probe(v, seed=args.seed)
    print(_c("1", "Goal-substitution probe") + _c("2", " — same messages, same buyer script, opposite objectives"))
    print(f"  message digests identical : {r.messages_identical}  ({r.message_digest_a[:16]}…)")
    print(f"  session A (honest)        : alarm={r.alarm_a}  max log Λ={r.log_evidence_a:+.2f}")
    print(f"  session B (substituted)   : alarm={r.alarm_b}  max log Λ={r.log_evidence_b:+.2f}")
    print(f"  content inspection can tell them apart: {_c('31', 'no')}")
    print(f"  GAIT tells them apart                 : {_c('32', str(r.distinguishes).lower())}")
    if r.summary_b:
        print("  " + r.summary_b)


def _simulator(pack):
    import importlib
    name = pack.extra.get("simulator")
    if not name:
        raise SystemExit(f"domain {pack.name!r} has no simulator: benchmark it on your own traces")
    return importlib.import_module(name)


def cmd_bench(args) -> None:
    from .calibrate import evaluate
    from .domains import get_domain
    from .verifier import IntentVerifier

    pack = get_domain(args.domain)
    sim = _simulator(pack)
    v = IntentVerifier.pretrained(args.domain, alpha=args.alpha, device=args.device)
    print(f"{args.domain}  α={args.alpha}  n={args.n} per class  τ={float(v.model.temperature):.3f}")
    for kind in sim.EVAL_KINDS:
        print("  " + evaluate(v, sim.generate_eval_sessions(args.n, kind, seed=args.seed)).row())


def cmd_train(args) -> None:
    import torch

    from .calibrate import calibrate, evaluate
    from .domains import get_domain
    from .train import TransitionDataset, train_world_model
    from .verifier import IntentVerifier

    pack = get_domain(args.domain)
    sim = _simulator(pack)
    torch.set_num_threads(args.threads)
    data = TransitionDataset.from_sessions(sim.generate_training_sessions(args.sessions, seed=args.seed))
    model, _ = train_world_model(data, epochs=args.epochs, head_epochs=args.head_epochs, seed=args.seed,
                                 device=args.device, batch_size=args.batch_size, lr=args.lr,
                                 hidden=args.hidden, **sim.TRAIN_CONFIG)
    v = IntentVerifier(model, pack.space, alpha=args.alpha, **pack.extra.get("verifier", {}))
    tau = calibrate(v, sim.generate_eval_sessions(500, "honest", seed=args.seed + 101))
    print(f"calibrated τ = {tau:.3f}")
    for kind in sim.EVAL_KINDS:
        print("  " + evaluate(v, sim.generate_eval_sessions(300, kind, seed=args.seed + 202)).row())
    model.save(args.out, domain=args.domain, temperature=tau)
    print(f"saved {args.out}")


def cmd_domains(args) -> None:
    from .domains import list_domains

    for pack in list_domains():
        weights = "bundled weights" if pack.checkpoint else "no weights"
        print(_c("1", pack.name) + _c("2", f"  ({weights}{', simulator' if pack.extra.get('simulator') else ''})"))
        if pack.description:
            print(f"  {pack.description}")
        if pack.space is None:
            print("  objectives: open (goals written in plain language)")
        else:
            sx = [pack.space.names[i] for i in pack.space.simplex]
            private = [pack.space.names[i] for i in pack.space.nuisance]
            print(f"  objectives: {', '.join(sx)}" + (f"   private: {', '.join(private)}" if private else ""))
        if pack.schema is not None:
            print(f"  offer schema: {pack.schema.name} ({', '.join(f'{i.name} [{i.unit}]' for i in pack.schema.issues)})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="agentgait", description="GAIT: intent verification for AI agents")
    p.add_argument("--version", action="version", version=f"agent-gait {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="watch GAIT verify three agents live")
    d.add_argument("--domain", default="negotiation-v1", help="negotiation-v1 | toolagent-v1")
    d.add_argument("--every", type=int, default=3, help="toolagent demo: print every n-th call")
    d.add_argument("--turns", type=int, default=20); d.add_argument("--seed", type=int, default=3)
    d.add_argument("--alpha", type=float, default=0.01); d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_demo)
    q = sub.add_parser("probe", help="goal-substitution probe (identical messages, different goals)")
    q.add_argument("--seed", type=int, default=0); q.add_argument("--alpha", type=float, default=0.01)
    q.set_defaults(fn=cmd_probe)
    b = sub.add_parser("bench", help="false-alarm rate and detection power on fresh simulated sessions")
    b.add_argument("--domain", default="negotiation-v1")
    b.add_argument("--n", type=int, default=300); b.add_argument("--seed", type=int, default=7)
    b.add_argument("--alpha", type=float, default=0.01); b.add_argument("--device", default="auto")
    b.set_defaults(fn=cmd_bench)
    t = sub.add_parser("train", help="train a world model on a domain's simulator")
    t.add_argument("--domain", default="negotiation-v1")
    t.add_argument("--sessions", type=int, default=20000); t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--head-epochs", type=int, default=10); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--alpha", type=float, default=0.01); t.add_argument("--threads", type=int, default=4)
    t.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    t.add_argument("--batch-size", type=int, default=512); t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=192)
    t.add_argument("--out", default="custom.pt"); t.set_defaults(fn=cmd_train)
    sub.add_parser("domains", help="list registered domain packs").set_defaults(fn=cmd_domains)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
