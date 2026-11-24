"""Guard a negotiation from raw wire messages and a plain-language declaration.

The counterparty speaks JSON one turn, XML the next, then English prose; the declaration is one sentence.
The protocol adapter turns each message into the offer vector the world model scores, and refuses anything
it cannot read unambiguously (that refusal is logged, never guessed around).

    python examples/raw_messages.py
"""
import numpy as np

from agentgait import NegotiationGuard
from agentgait.adapters import AdapterError
from agentgait.sim import negotiation as N
from agentgait.sim.text import render_payload

BOUNDS = N.DEFAULT_BOUNDS
FORMATS = ("json", "xml", "kv", "prose_en", "prose_it", "json_variant")


def to_units(x):
    return {k: lo + float(x[i]) * (hi - lo) for i, (k, (lo, hi)) in enumerate(BOUNDS.items())}


rng = np.random.default_rng(7)
liar = N.Counterparty(weights=np.array([0.05, 0.85, 0.05, 0.05]), firmness=0.4, reservation_price=0.3)
obs, our_offers = N.rollout(liar, rng, horizon=20)

guard = NegotiationGuard(BOUNDS, alpha=0.01)
guard.handshake("We are optimising for the lowest total cost; delivery speed comes second.",
                their_offer=render_payload(obs[0][:4], "json", rng), our_offer=to_units(obs[0][4:8]))
d = guard.session.declaration
print(f"declaration read as: {d.describe(guard.verifier.space)}   (commitment {d.commitment(guard.verifier.space):.0%})")

for t in range(20):
    msg = render_payload(obs[t + 1][:4], FORMATS[t % len(FORMATS)], rng)
    print(f"\n← {msg[:110]}{'…' if len(msg) > 110 else ''}")
    verdict = guard.on_turn(our_offer=to_units(our_offers[t]), their_offer=msg)
    print("  ", verdict)
    if verdict.triggered:
        break

try:
    guard.on_turn(to_units(our_offers[0]), '{"price": "112", "duration": 24}')
except AdapterError as e:
    print(f"\nunreadable message refused: {e}")

if guard.incident():
    print("\n" + guard.incident().summary)
