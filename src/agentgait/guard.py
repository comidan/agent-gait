"""Drop-in guard for agent-to-agent negotiations over A2A / MCP style messages.

    guard = NegotiationGuard(bounds={...})
    guard.handshake(declaration, their_offer, our_offer)
    for each turn:
        verdict = guard.on_turn(our_offer, their_offer)
        if verdict.triggered: halt and escalate guard.incident()
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .incident import IncidentRecord, Verdict
from .schema import Declaration
from .sim.negotiation import ISSUES, make_obs
from .verifier import IntentVerifier, VerificationSession

Offer = Mapping[str, float]


class NegotiationAdapter:
    """Maps offers in real units to the normalised observation space of `negotiation-v1`.

    ``bounds[issue] = (worst_for_supplier, best_for_supplier)``, e.g.
    ``{"price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)}``.
    The protocol state carries the counter-offer, our standing offer and the
    counterparty's last concession.
    """

    def __init__(self, bounds: Mapping[str, tuple[float, float]], horizon: int = 20):
        missing = set(ISSUES) - set(bounds)
        if missing:
            raise KeyError(f"bounds missing for issues: {sorted(missing)}")
        self.lo = np.array([bounds[k][0] for k in ISSUES], float)
        self.hi = np.array([bounds[k][1] for k in ISSUES], float)
        self.horizon = horizon
        self.t = 0
        self._c: np.ndarray | None = None

    def norm(self, offer: Offer) -> np.ndarray:
        x = np.array([float(offer[k]) for k in ISSUES])
        return np.clip((x - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def start(self, their_offer: Offer, our_offer: Offer) -> np.ndarray:
        self.t, self._c = 0, self.norm(their_offer)
        return make_obs(self._c, self.norm(our_offer), self._c, 0, self.horizon)

    def turn(self, our_offer: Offer, their_offer: Offer) -> tuple[np.ndarray, np.ndarray]:
        """Our offer at this turn and their response. Returns (action, next_obs)."""
        if self._c is None:
            raise RuntimeError("call start() first")
        b, c = self.norm(our_offer), self.norm(their_offer)
        self.t += 1
        obs = make_obs(c, b, self._c, min(self.t, self.horizon), self.horizon)
        self._c = c
        return b.astype(np.float32), obs


class NegotiationGuard:
    """Intent verification for a procurement negotiation, in three calls."""

    def __init__(self, bounds: Mapping[str, tuple[float, float]], alpha: float = 0.01,
                 verifier: IntentVerifier | None = None,
                 on_alert: Callable[[IncidentRecord], None] | None = None, horizon: int = 20):
        self.verifier = verifier or IntentVerifier.pretrained("negotiation-v1", alpha=alpha)
        self.verifier.on_alert = on_alert or self.verifier.on_alert
        self.adapter = NegotiationAdapter(bounds, horizon)
        self.session: VerificationSession | None = None

    def handshake(self, declaration: Declaration | Mapping, their_offer: Offer, our_offer: Offer,
                  session_id: str | None = None) -> str:
        """Escrow the counterparty's declaration. Returns its SHA-256 digest."""
        if not isinstance(declaration, Declaration):
            declaration = Declaration(**declaration)
        obs0 = self.adapter.start(their_offer, our_offer)
        self.session = self.verifier.open(declaration, obs0, session_id)
        return self.session.digest

    def on_turn(self, our_offer: Offer, their_offer: Offer) -> Verdict:
        if self.session is None:
            raise RuntimeError("call handshake() first")
        action, obs = self.adapter.turn(our_offer, their_offer)
        return self.session.step(action, obs)

    def incident(self) -> IncidentRecord | None:
        return self.session.incident() if self.session else None
