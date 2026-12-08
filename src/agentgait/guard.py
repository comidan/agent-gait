"""Drop-in guards for offer-based agent-to-agent protocols (negotiations, RFQs, bids) over A2A / MCP messages.

    guard = OfferGuard(verifier, schema)                  # any protocol described by an OfferSchema
    guard = NegotiationGuard(bounds={...})                # the bundled procurement preset
    guard.handshake(declaration, their_offer, our_offer)
    for each turn:
        verdict = guard.on_turn(our_offer, their_offer)
        if verdict.triggered: halt and escalate guard.incident()

The world model reads one state vector per turn. ``offer_state`` builds it from the counterparty's offer, ours and
the counterparty's last change; a world model trained on another layout plugs in its own ``featurise``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .incident import IncidentRecord, Verdict
from .offers import PROCUREMENT, OfferSchema
from .schema import Declaration
from .verifier import IntentVerifier, VerificationSession

Offer = Mapping[str, float]


def offer_state(theirs: np.ndarray, ours: np.ndarray, theirs_prev: np.ndarray, t: int, horizon: int) -> np.ndarray:
    """Default state: their offer | our standing offer | their change since their last offer | time (3n + 1)."""
    return np.concatenate([theirs, ours, theirs - theirs_prev, [t / horizon]]).astype(np.float32)


class OfferTracker:
    """Turns offers in real units into the world model's state, turn by turn, for any ``OfferSchema``."""

    def __init__(self, schema: OfferSchema, horizon: int = 20,
                 featurise: Callable[..., np.ndarray] = offer_state):
        self.schema, self.horizon, self.featurise = schema, horizon, featurise
        self.t = 0
        self._c: np.ndarray | None = None

    def norm(self, offer: Offer) -> np.ndarray:
        return self.schema.normalise(offer).astype(float)

    def start(self, their_offer: Offer, our_offer: Offer) -> np.ndarray:
        self.t, self._c = 0, self.norm(their_offer)
        return self.featurise(self._c, self.norm(our_offer), self._c, 0, self.horizon)

    def turn(self, our_offer: Offer, their_offer: Offer) -> tuple[np.ndarray, np.ndarray]:
        """Our offer at this turn and their response. Returns (action, next_obs)."""
        if self._c is None:
            raise RuntimeError("call start() first")
        b, c = self.norm(our_offer), self.norm(their_offer)
        self.t += 1
        obs = self.featurise(c, b, self._c, min(self.t, self.horizon), self.horizon)
        self._c = c
        return b.astype(np.float32), obs


class NegotiationAdapter(OfferTracker):
    """The procurement preset of ``OfferTracker`` (kept for backward compatibility).

    ``bounds[issue] = (worst_for_supplier, best_for_supplier)``, e.g.
    ``{"price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)}``."""

    def __init__(self, bounds: Mapping[str, tuple[float, float]], horizon: int = 20):
        super().__init__(PROCUREMENT.with_bounds(bounds), horizon)


class OfferGuard:
    """Intent verification for an offer-based protocol, in three calls.

    verifier         an ``IntentVerifier`` whose world model reads ``featurise``'s state layout
    schema           the protocol's issues (``agentgait.offers``); its bounds orient the 0-1 scale
    reader           reads raw wire messages; default: a strict ``MessageReader`` for ``schema``
    declaration_llm  optional LLM used to map plain-language declarations (validated against keywords)

    Offers may be dicts in real units, or raw wire messages (JSON / key-value / XML / prose): those go through the
    reader first. Declarations may be a ``Declaration``, a dict, or free text.
    """

    def __init__(self, verifier: IntentVerifier, schema: OfferSchema, *, horizon: int = 20, reader=None,
                 declaration_llm: Callable | None = None,
                 on_alert: Callable[[IncidentRecord], None] | None = None,
                 featurise: Callable[..., np.ndarray] = offer_state):
        from .adapters import MessageReader, PayloadAdapter
        self.verifier = verifier
        self.verifier.on_alert = on_alert or self.verifier.on_alert
        self.schema = schema
        self.adapter = OfferTracker(schema, horizon, featurise)
        self.reader = reader or MessageReader(PayloadAdapter(schema=schema))
        self.declaration_llm = declaration_llm
        self.session: VerificationSession | None = None
        self.unreadable: list[str] = []          # messages the reader refused, with reasons

    def _offer(self, offer) -> Offer:
        names = self.schema.names
        if isinstance(offer, Mapping) and set(offer) >= set(names) and all(
                isinstance(offer[k], (int, float)) for k in names):
            return offer
        from .adapters import AdapterError
        try:
            return self.reader.read(offer).values
        except AdapterError as e:
            self.unreadable.append(str(e))
            raise

    def _declaration(self, declaration, agent_id: str = "counterparty") -> Declaration:
        if isinstance(declaration, Declaration):
            return declaration
        if isinstance(declaration, str):
            from .adapters import declaration_from_text
            return declaration_from_text(agent_id, declaration, self.verifier.space, self.declaration_llm)
        return Declaration(**declaration)

    def handshake(self, declaration: Declaration | Mapping | str, their_offer, our_offer: Offer,
                  session_id: str | None = None, agent_id: str = "counterparty") -> str:
        """Escrow the counterparty's declaration. Returns its SHA-256 digest."""
        decl = self._declaration(declaration, agent_id)
        obs0 = self.adapter.start(self._offer(their_offer), our_offer)
        self.session = self.verifier.open(decl, obs0, session_id)
        return self.session.digest

    def on_turn(self, our_offer: Offer, their_offer) -> Verdict:
        """``their_offer``: a dict in real units or a raw message. An unreadable message raises AdapterError
        (strict by design); the reason is kept in ``unreadable``."""
        if self.session is None:
            raise RuntimeError("call handshake() first")
        action, obs = self.adapter.turn(our_offer, self._offer(their_offer))
        return self.session.step(action, obs)

    def redeclare(self, declaration, reason: str = "") -> str:
        """The counterparty announced a new objective through the protocol."""
        if self.session is None:
            raise RuntimeError("call handshake() first")
        self.session.redeclare(self._declaration(declaration, self.session.declaration.agent_id), reason)
        return self.session.digest

    def incident(self) -> IncidentRecord | None:
        return self.session.incident() if self.session else None


class NegotiationGuard(OfferGuard):
    """The procurement preset: the bundled ``negotiation-v1`` world model and the four-issue procurement schema.

    ``bounds[issue] = (worst_for_supplier, best_for_supplier)`` for price, duration, lead_time and volume."""

    def __init__(self, bounds: Mapping[str, tuple[float, float]], alpha: float = 0.01,
                 verifier: IntentVerifier | None = None,
                 on_alert: Callable[[IncidentRecord], None] | None = None, horizon: int = 20,
                 reader=None, declaration_llm: Callable | None = None):
        super().__init__(verifier or IntentVerifier.pretrained("negotiation-v1", alpha=alpha),
                         PROCUREMENT.with_bounds(bounds), horizon=horizon, reader=reader,
                         declaration_llm=declaration_llm, on_alert=on_alert)
