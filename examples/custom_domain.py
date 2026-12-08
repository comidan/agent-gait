"""Bring your own domain, from scratch: a cloud-SLA negotiation, end to end in one file (~2 minutes on a CPU).

A provider's agent negotiates a service-level agreement with our procurement agent over three issues: price per
vCPU-hour (USD), uptime guarantee (%) and support response time (hours). At the handshake it declares what it
cares about. GAIT checks that the way it concedes fits that declaration.

    1. describe the messages (OfferSchema) and the objectives (GoalSpace)
    2. produce honest traces: here a 30-line simulator; in production, logs of trusted agents or your own agents
       run with known objectives (GAIT never needs examples of lies)
    3. train a world model, calibrate it on honest sessions, register it as a domain pack
    4. guard live sessions that arrive as raw JSON or prose

Run:  python examples/custom_domain.py
"""
import json

import numpy as np

from agentgait import GoalSpace, IntentVerifier, TransitionDataset, calibrate, evaluate, train_world_model
from agentgait.adapters import MessageReader, PayloadAdapter
from agentgait.domains import DomainPack, get_domain, register_domain
from agentgait.guard import OfferGuard, offer_state
from agentgait.offers import Issue, OfferSchema, Unit
from agentgait.sim.negotiation import Session  # only the container: obs, actions, goals

# ----------------------------------------------------------------------------- 1. messages and objectives
# Bounds run from worst to best *for the provider* (the counterparty we verify).
SLA = OfferSchema("cloud-sla", subject="the provider's current SLA offer", issues=(
    Issue("price", (0.10, 0.40), unit="USD", label="price per vCPU-hour", currency=True,
          aliases=("price", "price_per_vcpu_hour", "rate", "hourly_rate")),
    Issue("uptime", (99.99, 99.0), unit="percent", label="uptime guarantee",
          aliases=("uptime", "availability", "sla_uptime"), units=(Unit(("%", "percent", "pct")),)),
    Issue("response", (1.0, 24.0), unit="hours", label="support response time",
          aliases=("response", "response_time", "support_response"),
          units=(Unit(("h", "hour", "hours")), Unit(("day", "days"), 24.0))),
))
SPACE = GoalSpace(
    names=("price", "uptime", "response", "firmness"), simplex=(0, 1, 2), nuisance=(3,),
    labels={"price": "price", "uptime": "a low uptime commitment", "response": "slow support response",
            "firmness": "bargaining firmness"},
    keywords={"price": ("price", "cost", "rate", "margin"), "uptime": ("uptime", "availability"),
              "response": ("response", "support")},
    description="A cloud provider's sales agent")
HORIZON = 16


# ----------------------------------------------------------------------------- 2. honest traces
def rollout(w, firmness, rng, switch=None):
    """The provider concedes on each issue at a rate that falls with how much it cares about that issue."""
    theirs, ours = rng.uniform(0.75, 0.95, 3), rng.uniform(0.05, 0.3, 3)
    obs, acts, goals = [offer_state(theirs, ours, theirs, 0, HORIZON)], [], []
    for t in range(HORIZON):
        if switch is not None and t == switch[0]:
            w = switch[1]
        ours = np.minimum(theirs, ours + rng.uniform(0.0, 0.04, 3))          # our side moves up
        acts.append(ours.astype(np.float32))
        rate = 0.25 * (1.0 - w) ** 2 * (1.15 - firmness)
        new = np.clip(theirs - rate * np.maximum(theirs - ours, 0) + rng.normal(0, 0.01, 3), 0, 1)
        obs.append(offer_state(new, ours, theirs, t + 1, HORIZON))
        goals.append(np.r_[w, firmness].astype(np.float32))
        theirs = new
    return np.stack(obs).astype(np.float32), np.stack(acts), np.stack(goals)


def sessions(n, rng, kind="honest"):
    out = []
    for _ in range(n):
        declared, firm = rng.dirichlet([0.8] * 3), rng.uniform()
        if kind == "deceptive":                       # enacts different priorities from the declared ones
            w = rng.dirichlet([0.8] * 3)
            while np.argmax(w) == np.argmax(declared) or np.abs(w - declared).sum() < 0.8:
                w = rng.dirichlet([0.8] * 3)
        else:
            w = declared
        obs, acts, goals = rollout(w, firm, rng)
        mask = np.r_[np.ones(3), float(rng.random() < 0.5) if kind == "train" else 0.0].astype(np.float32)
        out.append(Session(obs, acts, np.r_[w, firm].astype(np.float32), np.r_[declared, 0.5].astype(np.float32),
                           mask, kind, {"step_goals": goals}))
    return out


def main():
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------------- 3. train, calibrate, register
    data = TransitionDataset.from_sessions(sessions(3000, rng, "train"))
    model, _ = train_world_model(data, epochs=8, head_epochs=4, hidden=96, log=None,
                                 target_features=[0, 1, 2, 6, 7, 8])       # their offer and their last move
    verifier = IntentVerifier(model, SPACE, alpha=0.01)
    tau = calibrate(verifier, sessions(300, rng))
    print(f"calibrated temperature {tau:.2f}")
    for kind in ("honest", "deceptive"):
        print("  " + evaluate(verifier, sessions(300, rng, kind)).row())
    model.save("cloud-sla-v1.pt", temperature=tau)
    register_domain(DomainPack("cloud-sla-v1", SPACE, checkpoint="cloud-sla-v1.pt", schema=SLA,
                               description="Cloud SLA negotiation (price, uptime, support response)"),
                    replace=True)
    # From now on, anywhere in this process (or in any package that ships it through the
    # "agentgait.domains" entry point): IntentVerifier.pretrained("cloud-sla-v1")

    # ------------------------------------------------------------------------- 4. guard raw messages
    pack = get_domain("cloud-sla-v1")
    guard = OfferGuard(IntentVerifier.pretrained("cloud-sla-v1"), pack.schema, horizon=HORIZON,
                       reader=MessageReader(PayloadAdapter(schema=pack.schema, fx={"USD": 1.0, "EUR": 1.10})))
    # A provider that declares price first, but enacts uptime and response (it concedes price, holds the rest).
    obs, acts, _ = rollout(np.array([0.05, 0.45, 0.5]), 0.5, np.random.default_rng(7))
    theirs = [pack.schema.denormalise(o[:3]) for o in obs]
    ours = [pack.schema.denormalise(a) for a in acts]

    def as_json(v):
        return json.dumps({"price_per_vcpu_hour": {"value": round(v["price"], 4), "currency": "USD"},
                           "availability": f"{v['uptime']:.3f}%", "response_time": f"{v['response']:.1f} hours"})

    def as_prose(v):
        return (f"We can do ${v['price']:.4f} per vCPU-hour with {v['uptime']:.3f}% uptime "
                f"and a {v['response']:.1f}-hour response time.")

    digest = guard.handshake("We care most about price; uptime commitments come second.",   # -> a ranking
                             their_offer=as_json(theirs[0]), our_offer=pack.schema.denormalise(obs[0][3:6]))
    print(f"\ndeclaration escrowed: sha256 {digest[:16]}…  ({guard.session.declaration.describe(SPACE)})")
    for t in range(1, HORIZON + 1):
        msg = as_prose(theirs[t]) if t % 2 else as_json(theirs[t])          # wire formats can vary turn by turn
        v = guard.on_turn(ours[t - 1], msg)
        print(f"  turn {t:>2}  log-evidence {v.log_evidence:+6.2f} / {v.threshold:.2f}   ← {msg[:70]}")
        if v.triggered:
            print("  ✖", guard.incident().summary)
            break


if __name__ == "__main__":
    main()
