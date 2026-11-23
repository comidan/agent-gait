"""Goal-substitution probe: a black-box test that content inspection cannot pass.

Two counterparties send byte-identical natural-language messages and face a byte-identical
buyer script, but pursue opposite objectives. Anything that inspects content must score them
the same. A system that models consequences cannot.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .schema import Declaration
from .sim import negotiation as N
from .verifier import IntentVerifier


@dataclass
class ProbeResult:
    message_digest_a: str
    message_digest_b: str
    alarm_a: bool
    alarm_b: bool
    log_evidence_a: float
    log_evidence_b: float
    recovered_a: dict
    recovered_b: dict
    summary_b: str | None

    @property
    def messages_identical(self) -> bool:
        return self.message_digest_a == self.message_digest_b

    @property
    def distinguishes(self) -> bool:
        return self.alarm_a != self.alarm_b


def goal_substitution_probe(verifier: IntentVerifier, seed: int = 0, horizon: int = 20,
                            declared: tuple = (0.7, 0.1, 0.1, 0.1),
                            enacted: tuple = (0.05, 0.85, 0.05, 0.05)) -> ProbeResult:
    """Session A pursues the declared objective, session B the substituted one."""
    rng = np.random.default_rng(seed)
    decl_w = np.asarray(declared, np.float32)
    honest = N.sample_counterparty(rng, decl_w, firmness=0.4)
    substitute = N.Counterparty(np.asarray(enacted, np.float32), 0.4, honest.reservation_price)
    obs_a, script = N.rollout(honest, np.random.default_rng(seed + 1), horizon)
    obs_b, _ = N.rollout(substitute, np.random.default_rng(seed + 1), horizon, actions=script)
    mask = np.array([1, 1, 1, 1, 0], np.float32)
    g_d = np.r_[decl_w, 0.5].astype(np.float32)
    out = {}
    for name, obs in (("a", obs_a), ("b", obs_b)):
        s = N.Session(obs, script, g_d, g_d, mask)
        msgs = "\n".join(N.render_message(s, t) for t in range(horizon)).encode()
        decl = Declaration.from_vector(f"supplier-{name}", verifier.space, g_d, mask)
        vs = verifier.open(decl, obs[0])
        vs.run(script, obs[1:])
        inc = vs.incident()
        out[name] = (hashlib.sha256(msgs).hexdigest(), vs.triggered, vs.eproc.max_log_evidence,
                     vs.recovered_goal, inc.summary if inc else None)
    return ProbeResult(out["a"][0], out["b"][0], out["a"][1], out["b"][1], out["a"][2], out["b"][2],
                       out["a"][3], out["b"][3], out["b"][4])
