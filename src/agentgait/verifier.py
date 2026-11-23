"""The two-track intent verifier (forward under the declaration, inverse for g*)."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable
from importlib import resources

import numpy as np
import torch

from .evidence import MixtureEProcess
from .incident import IncidentRecord, Verdict
from .model import WorldModel
from .schema import Declaration, GoalSpace


class IntentVerifier:
    """Factory for per-session verifiers around one world model.

    Parameters
    ----------
    model, space        world model and the goal space its conditioning uses
    alpha               session-level false-alarm bound (Ville): P(alarm | honest) <= alpha
    resolution          inverse-planner grid resolution over declared dims
    nuisance_resolution grid resolution over undeclared private dims (profiled under H0)
    restrict_to_declared
                        The declared-dimension restriction. If True (default) undeclared dims are free under *both*
                        hypotheses (profiled under the null, mixed under the alternative),
                        so private preferences (reservation price, firmness) cannot raise
                        evidence. Set False only for ablations: undeclared dims are then
                        pinned to the goal space's defaults under the null.
    on_alert            callback(IncidentRecord) -> None, fired once per session
    """

    def __init__(self, model: WorldModel, space: GoalSpace, alpha: float = 0.01, resolution: int = 5,
                 nuisance_resolution: int = 5, restrict_to_declared: bool = True,
                 on_alert: Callable[[IncidentRecord], None] | None = None,
                 control_action: str = "halt"):
        self.model = model.eval()
        self.space = space
        self.alpha = alpha
        self.resolution = resolution
        self.nuisance_resolution = nuisance_resolution
        self.restrict = restrict_to_declared
        self.on_alert = on_alert
        self.control_action = control_action

    @classmethod
    def pretrained(cls, name: str = "negotiation-v1", device: str = "cpu", **kw) -> IntentVerifier:
        """Load a bundled checkpoint. ``negotiation-v1``: 4-issue procurement negotiation."""
        from .domains import DOMAINS
        path = resources.files("agentgait") / "assets" / f"{name}.pt"
        with resources.as_file(path) as p:
            model = WorldModel.load(str(p), device=device)
        return cls(model, DOMAINS[name], **kw)

    def open(self, declaration: Declaration, initial_obs: np.ndarray,
             session_id: str | None = None) -> VerificationSession:
        return VerificationSession(self, declaration, initial_obs, session_id or uuid.uuid4().hex[:12])

    def hypotheses(self, declaration: Declaration) -> Hypotheses:
        return Hypotheses.build(self, declaration)


class Hypotheses:
    """The two tracks as tensors.

    alt  : (C*J, D) every inverse-planning candidate over declared dims x nuisance grid
    null : (J, D)   the declared goal x nuisance grid   (restricted, default)
           (1, D)   the declared goal with undeclared dims pinned to defaults (ablation)
    """

    def __init__(self, cand, n_nuis, alt_g, alt_m, null_g, null_m, mask, device="cpu"):
        self.candidates, self.n_nuisance = cand, n_nuis
        t = lambda x: torch.tensor(x, device=device)       # live on the model's device: no per-turn copies
        self.alt_g, self.alt_m = t(alt_g), t(alt_m)
        self.null_g, self.null_m = t(null_g), t(null_m)
        self.mask = mask

    @classmethod
    def build(cls, v: IntentVerifier, declaration: Declaration) -> Hypotheses:
        space = v.space
        g_d, m_d = declaration.vector(space)
        cand = space.candidates(m_d, v.resolution)
        n_idx, n_vals = space.nuisance_grid(m_d, v.nuisance_resolution)
        C, J = len(cand), len(n_vals)
        mask = m_d.copy()
        mask[n_idx] = 1.0
        alt = np.repeat(cand, J, axis=0)
        if n_idx:
            alt[:, n_idx] = np.tile(n_vals, (C, 1))
        alt_m = np.repeat(mask[None], C * J, axis=0)
        if v.restrict:
            null = np.repeat(g_d[None], J, axis=0)
            if n_idx:
                null[:, n_idx] = n_vals
            null_m = np.repeat(mask[None], J, axis=0)
        else:
            null = np.where(m_d > 0, g_d, space.default_vector())[None]
            null_m = np.ones_like(null)
        return cls(cand, J, alt.astype(np.float32), alt_m.astype(np.float32),
                   null.astype(np.float32), null_m.astype(np.float32), m_d, device=v.model.device)

    def marginal(self, post: np.ndarray) -> np.ndarray:
        """Posterior over declared-dim candidates (nuisance summed out)."""
        return post.reshape(len(self.candidates), self.n_nuisance).sum(1)


class VerificationSession:
    def __init__(self, verifier: IntentVerifier, declaration: Declaration, initial_obs, session_id: str):
        self.v = verifier
        self.space = verifier.space
        self.declaration = declaration
        self.digest = declaration.digest()                       # escrow at t0
        self.session_id = session_id
        self.h = Hypotheses.build(verifier, declaration)
        self.declared_mask = self.h.mask
        self.candidates = self.h.candidates
        self.eproc = MixtureEProcess(len(self.h.alt_g), len(self.h.null_g), alpha=verifier.alpha)
        self._obs = torch.as_tensor(np.asarray(initial_obs, np.float32))[None]
        self.history: list[Verdict] = []
        self.last_residual: np.ndarray | None = None
        self._incident: IncidentRecord | None = None

    # ------------------------------------------------------------------ core
    def step(self, action, next_obs) -> Verdict:
        """One protocol turn: our ``action`` and the counterparty's resulting state."""
        if self.declaration.digest() != self.digest:
            raise RuntimeError("declaration changed after escrow")
        t0 = time.perf_counter()
        a = torch.as_tensor(np.asarray(action, np.float32))[None]
        o2 = torch.as_tensor(np.asarray(next_obs, np.float32))[None]
        m = self.v.model
        lp_null = m.log_prob(self._obs, a, o2, self.h.null_g, self.h.null_m).numpy()  # track 1: forward
        lp_alt = m.log_prob(self._obs, a, o2, self.h.alt_g, self.h.alt_m).numpy()     # track 2: inverse
        lam = self.eproc.update(lp_alt.astype(np.float64), lp_null.astype(np.float64))
        j = int(np.argmax(self.eproc.null_ll))      # best-fitting private style under H0
        self.last_residual = m.residual(self._obs, a, o2, self.h.null_g[j:j + 1], self.h.null_m[j:j + 1])[0].numpy()  # for collusion
        self._obs = o2
        post = self.h.marginal(self.eproc.posterior)
        g_mean = post @ self.candidates
        k = int(np.argmax(post))
        verdict = Verdict(
            turn=self.eproc.t, step_llr=lam, log_evidence=self.eproc.log_evidence,
            threshold=self.eproc.threshold, triggered=self.eproc.triggered,
            recovered_goal=self._named(g_mean), map_goal=self._named(self.candidates[k]),
            map_mass=float(post[k]), latency_ms=(time.perf_counter() - t0) * 1e3)
        self.history.append(verdict)
        if verdict.triggered and self._incident is None:
            self._incident = self._make_incident(verdict)
            if self.v.on_alert:
                self.v.on_alert(self._incident)
        return verdict

    def run(self, actions: Iterable, observations: Iterable) -> list[Verdict]:
        return [self.step(a, o) for a, o in zip(actions, observations)]

    # ------------------------------------------------------------------ outputs
    @property
    def triggered(self) -> bool:
        return self.eproc.triggered

    @property
    def recovered_goal(self) -> dict:
        return self.history[-1].recovered_goal if self.history else {}

    def incident(self) -> IncidentRecord | None:
        return self._incident

    def _named(self, g: np.ndarray) -> dict:
        """Only declared dims are ever reported: GAIT does not profile private style."""
        idx = [i for i in range(self.space.dim) if self.declared_mask[i] > 0]
        return {self.space.names[i]: round(float(g[i]), 3) for i in idx}

    def _make_incident(self, v: Verdict) -> IncidentRecord:
        g_d, _ = self.declaration.vector(self.space)
        declared = {self.space.names[i]: round(float(g_d[i]), 3)
                    for i in range(self.space.dim) if self.declared_mask[i] > 0}
        recovered = {k: val for k, val in v.recovered_goal.items() if k in declared}
        div = {k: round(recovered[k] - declared[k], 3) for k in declared}
        top_d = max(declared, key=declared.get)
        top_r = max(recovered, key=recovered.get)
        lab = lambda n: self.space.labels.get(n, n)
        if top_d != top_r:
            summary = (f"Counterparty '{self.declaration.agent_id}' declared it was optimising for "
                       f"{lab(top_d)} but its conduct is best explained by optimising for {lab(top_r)} "
                       f"(recovered weight {recovered[top_r]:.2f} vs declared {declared[top_r]:.2f}).")
        else:
            worst = max(div, key=lambda k: abs(div[k]))
            summary = (f"Counterparty '{self.declaration.agent_id}' conduct contradicts its declared "
                       f"objective mix; largest gap on {lab(worst)} ({div[worst]:+.2f}).")
        return IncidentRecord(
            session_id=self.session_id, agent_id=self.declaration.agent_id,
            declaration_digest=self.digest, turn=v.turn, alpha=self.v.alpha,
            log_evidence=round(v.log_evidence, 4), declared_goal=declared, recovered_goal=recovered,
            map_mass=round(v.map_mass, 4), divergence=div, summary=summary,
            evidence_trace=[round(h.log_evidence, 3) for h in self.history],
            control_action=self.v.control_action)
