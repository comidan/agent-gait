"""Quickstart: guard a procurement negotiation in real units.

    python examples/quickstart.py
"""
import numpy as np

from agentgait import NegotiationGuard
from agentgait.sim import negotiation as N

BOUNDS = {                     # (worst for supplier, best for supplier)
    "price": (80.0, 140.0),    # EUR / unit
    "duration": (6, 36),       # contract months
    "lead_time": (7, 60),      # delivery days
    "volume": (1_000, 20_000),  # committed units
}


def to_units(x):
    return {k: lo + float(x[i]) * (hi - lo) for i, (k, (lo, hi)) in enumerate(BOUNDS.items())}


# A supplier agent that *says* it is optimising price, but is really fighting for a long contract.
rng = np.random.default_rng(42)
liar = N.Counterparty(weights=np.array([0.05, 0.85, 0.05, 0.05]), firmness=0.4, reservation_price=0.3)
obs, our_offers = N.rollout(liar, rng, horizon=20)

guard = NegotiationGuard(BOUNDS, alpha=0.01)
digest = guard.handshake(
    {"agent_id": "supplier-bot-7", "principal": "Contoso Metals", "mandate": "RFQ-2026-118",
     "goals": {"price": 0.7, "duration": 0.1, "lead_time": 0.1, "volume": 0.1}},
    their_offer=to_units(obs[0][:4]), our_offer=to_units(obs[0][4:8]))
print(f"declaration escrowed: sha256:{digest[:16]}…")

for t in range(20):
    verdict = guard.on_turn(our_offer=to_units(our_offers[t]), their_offer=to_units(obs[t + 1][:4]))
    print(verdict)
    if verdict.triggered:
        break

incident = guard.incident()
if incident:
    print("\n" + incident.summary)
    print(incident.to_json())
