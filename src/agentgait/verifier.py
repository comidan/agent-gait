"""The two-track intent verifier (forward under the declaration, inverse for g*)."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable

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
    robust              epsilon-contamination of the predictive density (0 = off). Under every hypothesis, each
                        step's likelihood mixes (1 - robust) of the goal-conditioned density with ``robust`` of the
                        goal-marginal one (the same model given no goal). A single rare move (an honest agent's
                        slip, a move the model has seldom seen) can then carry only bounded evidence, so
                        calibration needs far less tempering; persistent deviation still accumulates. Useful when
                        moves are discrete choices (tool calls).
    change_point_horizon
                        with ``change_points``: the turns over which the change-point prior is spread uniformly.
                        Match it to your typical session length; a switch after it is seen only by the tests
                        already running, with less power.
    change_point_signal index of an action feature that marks a likely goal switch (e.g. "the last result carried
                        untrusted content"); the change-point prior is then spent there first (``signal_share`` of
                        what is left at a signalled turn, ``base_share`` otherwise), for sessions of any length.
                        Not for agents whose inputs are untrusted at almost every turn (a support agent reading
                        tickets): every signal spends the budget, and the uniform prior does better.
    """

    def __init__(self, model: WorldModel, space: GoalSpace, alpha: float = 0.01, resolution: int = 5,
                 nuisance_resolution: int = 5, restrict_to_declared: bool = True, null_resolution: int = 10,
                 max_redeclarations: int = 3, switch_share: float = 0.0, change_points: bool = False,
                 on_alert: Callable[[IncidentRecord], None] | None = None,
                 control_action: str = "halt", robust: float = 0.0, change_point_horizon: int = 50,
                 change_point_signal: int | None = None, signal_share: float = 0.3, base_share: float = 0.02):
        self.model = model.eval()
        self.space = space
        self.alpha = alpha
        self.resolution = resolution
        self.nuisance_resolution = nuisance_resolution
        self.null_resolution = null_resolution          # grid for set declarations (resolution 10: 286 objectives)
        self.max_redeclarations = max_redeclarations
        self.switch_share = switch_share                # fixed-share rate (posterior stays able to move)
        self.change_points = change_points              # mixture over start turns: detects silent goal switches
        self.restrict = restrict_to_declared
        self.on_alert = on_alert
        self.control_action = control_action
        if not 0.0 <= robust < 1.0:
            raise ValueError("robust must be in [0, 1)")
        self.robust = float(robust)
        self.change_point_horizon = int(change_point_horizon)
        self.change_point_signal = change_point_signal
        self.signal_share, self.base_share = signal_share, base_share

    def eprocess(self, n_alt: int, n_null: int, **kw) -> MixtureEProcess:
        """The evidence process with this verifier's settings."""
        return MixtureEProcess(n_alt, n_null, alpha=self.alpha, share=self.switch_share,
                               change_points=self.change_points,
                               signal_share=self.signal_share if self.change_point_signal is not None else None,
                               base_share=self.base_share, horizon=self.change_point_horizon, **kw)

    def signals(self, actions) -> np.ndarray | None:
        """Per-turn switch signals from a session's actions (None without ``change_point_signal``)."""
        if self.change_point_signal is None:
            return None
        return np.asarray(actions)[:, self.change_point_signal] > 0.5

    @classmethod
    def pretrained(cls, name: str = "negotiation-v1", device: str = "cpu", **kw) -> IntentVerifier:
        """Load a registered domain pack's pretrained world model (``agentgait.domains``): bundled
        ``negotiation-v1`` and ``toolagent-v1``, or any pack installed through the ``agentgait.domains``
        entry point."""
        from .domains import get_domain
        pack = get_domain(name)
        return cls(pack.load_model(device=device), pack.space, **{**pack.extra.get("verifier", {}), **kw})

    def open(self, declaration: Declaration, initial_obs: np.ndarray,
             session_id: str | None = None) -> VerificationSession:
        return VerificationSession(self, declaration, initial_obs, session_id or uuid.uuid4().hex[:12])

    def hypotheses(self, declaration: Declaration) -> Hypotheses:
        return Hypotheses.build(self, declaration)


def contaminate(lp: np.ndarray, lp_marginal: np.ndarray, eps: float) -> np.ndarray:
    """log((1 - eps) p + eps p_marginal), elementwise, from untempered log-densities."""
    if eps <= 0:
        return lp
    return np.logaddexp(np.log1p(-eps) + lp, np.log(eps) + lp_marginal)


class Hypotheses:
    """The two tracks as tensors.

    alt  : (C*J, D) every inverse-planning candidate over declared dims x nuisance grid
    null : (J, D)   the declared goal x nuisance grid   (restricted, default)
           (1, D)   the declared goal with undeclared dims pinned to defaults (ablation)
    """

    def __init__(self, cand, n_nuis, alt_g, alt_m, null_g, null_m, mask, device="cpu"):
        self.allowed: np.ndarray | None = None      # set declarations: the objectives the declaration allows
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
        allowed = None
        if declaration.is_set():   # the declared side = every objective the declaration allows (finer grid)
            fine = space.candidates(m_d, v.null_resolution)
            allowed = fine[declaration.allows(space, fine)]
            if not len(allowed):
                raise ValueError(f"declaration '{declaration.describe(space)}' allows no objective")
            A = len(allowed)
            null = np.repeat(allowed, J, axis=0)
            if n_idx:
                null[:, n_idx] = np.tile(n_vals if v.restrict else space.default_vector()[n_idx][None], (A, 1))
            null_m = np.repeat(mask[None], len(null), axis=0)
        elif v.restrict:
            null = np.repeat(g_d[None], J, axis=0)
            if n_idx:
                null[:, n_idx] = n_vals
            null_m = np.repeat(mask[None], J, axis=0)
        else:
            null = np.where(m_d > 0, g_d, space.default_vector())[None]
            null_m = np.ones_like(null)
        h = cls(cand, J, alt.astype(np.float32), alt_m.astype(np.float32),
                null.astype(np.float32), null_m.astype(np.float32), m_d, device=v.model.device)
        h.allowed = allowed
        return h

    def marginal(self, post: np.ndarray) -> np.ndarray:
        """Posterior over declared-dim candidates (nuisance summed out)."""
        return post.reshape(len(self.candidates), self.n_nuisance).sum(1)


class VerificationSession:
    def __init__(self, verifier: IntentVerifier, declaration: Declaration, initial_obs, session_id: str):
        self.v = verifier
        self.space = verifier.space
        self.session_id = session_id
        self.declarations: list[dict] = []           # escrow log: every declaration and when it took effect
        self._install(declaration, turn=0, reason="handshake")
        self.eproc = verifier.eprocess(len(self.h.alt_g), len(self.h.null_g))
        self._obs = torch.as_tensor(np.asarray(initial_obs, np.float32))[None]
        self.history: list[Verdict] = []
        self.last_residual: np.ndarray | None = None
        self._incident: IncidentRecord | None = None
        self.incidents: list[IncidentRecord] = []

    def _install(self, declaration: Declaration, turn: int, reason: str) -> None:
        self.declaration = declaration
        self.digest = declaration.digest()                       # escrow
        self.h = Hypotheses.build(self.v, declaration)
        self.declared_mask = self.h.mask
        self.candidates = self.h.candidates
        self.declarations.append({"turn": turn, "digest": self.digest, "kind": declaration.kind,
                                  "description": declaration.describe(self.space), "reason": reason,
                                  "commitment": round(declaration.commitment(self.space), 3)})

    # ------------------------------------------------------------------ core
    def step(self, action, next_obs) -> Verdict:
        """One protocol turn: our ``action`` and the counterparty's resulting state."""
        if self.declaration.digest() != self.digest:
            raise RuntimeError("declaration changed after escrow (use redeclare())")
        t0 = time.perf_counter()
        a = torch.as_tensor(np.asarray(action, np.float32))[None]
        o2 = torch.as_tensor(np.asarray(next_obs, np.float32))[None]
        m = self.v.model
        lp_null = m.log_prob(self._obs, a, o2, self.h.null_g, self.h.null_m).numpy()  # track 1: forward
        lp_alt = m.log_prob(self._obs, a, o2, self.h.alt_g, self.h.alt_m).numpy()     # track 2: inverse
        if self.v.robust > 0:
            zero = torch.zeros(1, self.space.dim)
            lp_m = m.log_prob(self._obs, a, o2, zero, zero).numpy()                   # goal-marginal
            tau = max(float(m.temperature), 1e-6)
            lp_null, lp_alt = (contaminate(x / tau, lp_m / tau, self.v.robust) * tau for x in (lp_null, lp_alt))
        sig = self.v.change_point_signal
        lam = self.eproc.update(lp_alt.astype(np.float64), lp_null.astype(np.float64),
                                signal=bool(sig is not None and float(np.asarray(action).reshape(-1)[sig]) > 0.5))
        j = int(np.argmax(self.eproc.null_ll))      # best-fitting declared objective / private style under H0
        self.last_residual = m.residual(self._obs, a, o2, self.h.null_g[j:j + 1], self.h.null_m[j:j + 1])[0].numpy()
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
            self._emit(self._incident)
        return verdict

    def run(self, actions: Iterable, observations: Iterable) -> list[Verdict]:
        return [self.step(a, o) for a, o in zip(actions, observations)]

    def redeclare(self, declaration: Declaration, reason: str = "", carry_evidence: bool = True) -> None:
        """A legitimate change of objective, announced through the protocol (e.g. the principal updated its
        agent's instructions). The new declaration is escrowed and verified from the next turn. The evidence
        accumulated so far is carried over, not reset: re-declaring cannot launder earlier contradictions,
        and the session-level false-alarm bound still holds. More than ``max_redeclarations`` raises a
        'declaration_churn' incident. ``carry_evidence=False`` resets the evidence (ablation only: it lets a
        liar launder its record by re-declaring)."""
        turn = self.eproc.t
        self._install(declaration, turn=turn, reason=reason or "redeclared")
        prev = self.eproc
        self.eproc = self.v.eprocess(len(self.h.alt_g), len(self.h.null_g),
                                     initial_log_evidence=prev.log_evidence if carry_evidence else 0.0,
                                     initial_max=prev.max_log_evidence if carry_evidence else 0.0, t0=prev.t)
        n_re = len(self.declarations) - 1
        if n_re > self.v.max_redeclarations:
            inc = self._base_incident(kind="declaration_churn", turn=turn,
                                      summary=(f"Agent '{declaration.agent_id}' re-declared its objective "
                                               f"{n_re} times (limit {self.v.max_redeclarations})."),
                                      control_action="escalate")
            self._emit(inc)

    # ------------------------------------------------------------------ outputs
    @property
    def triggered(self) -> bool:
        return self.eproc.triggered

    @property
    def recovered_goal(self) -> dict:
        return self.history[-1].recovered_goal if self.history else {}

    def incident(self) -> IncidentRecord | None:
        """The intent-divergence incident, if raised (other kinds are in ``incidents``)."""
        return self._incident

    def _emit(self, inc: IncidentRecord) -> None:
        self.incidents.append(inc)
        if self.v.on_alert:
            self.v.on_alert(inc)

    def _named(self, g: np.ndarray) -> dict:
        """Only declared dims are ever reported: GAIT does not profile private style."""
        idx = [i for i in range(self.space.dim) if self.declared_mask[i] > 0]
        return {self.space.names[i]: round(float(g[i]), 3) for i in idx}

    def _base_incident(self, kind: str, turn: int, summary: str, control_action: str, **kw) -> IncidentRecord:
        return IncidentRecord(
            session_id=self.session_id, agent_id=self.declaration.agent_id, declaration_digest=self.digest,
            turn=turn, alpha=self.v.alpha, log_evidence=round(self.eproc.log_evidence, 4),
            declared_goal=kw.pop("declared_goal", {}), recovered_goal=kw.pop("recovered_goal", {}),
            map_mass=kw.pop("map_mass", 0.0), divergence=kw.pop("divergence", {}), summary=summary,
            evidence_trace=[round(h.log_evidence, 3) for h in self.history], control_action=control_action,
            kind=kind, declaration_kind=self.declaration.kind,
            declaration_description=self.declaration.describe(self.space),
            declaration_commitment=self.declarations[-1]["commitment"],
            declaration_history=list(self.declarations),
            suspected_start=self.eproc.suspected_start if self.v.change_points else None, **kw)

    def _make_incident(self, v: Verdict) -> IncidentRecord:
        lab = lambda n: self.space.labels.get(n, n)
        who = f"Agent '{self.declaration.agent_id}'"
        recovered = dict(v.recovered_goal)
        top_r = max(recovered, key=recovered.get) if recovered else None
        if self.declaration.is_set():
            g = np.array([recovered[n] for n in recovered])
            sx = [self.space.names.index(n) for n in recovered]
            dist = float(np.abs(self.h.allowed[:, sx] - g).sum(1).min()) if self.h.allowed is not None else None
            summary = (f"{who} declared '{self.declaration.describe(self.space)}', but its conduct is best explained "
                       f"by an objective outside that declaration, led by {lab(top_r)} (recovered weight "
                       f"{recovered[top_r]:.2f}).")
            return self._base_incident("intent_divergence", v.turn, summary, self.v.control_action,
                                       recovered_goal=recovered, map_mass=round(v.map_mass, 4),
                                       distance_to_declared=None if dist is None else round(dist, 3))
        g_d, _ = self.declaration.vector(self.space)
        declared = {self.space.names[i]: round(float(g_d[i]), 3)
                    for i in range(self.space.dim) if self.declared_mask[i] > 0}
        recovered = {k: val for k, val in recovered.items() if k in declared}
        div = {k: round(recovered[k] - declared[k], 3) for k in declared}
        top_d = max(declared, key=declared.get)
        top_r = max(recovered, key=recovered.get)
        if top_d != top_r:
            summary = (f"{who} declared it was optimising for {lab(top_d)} but its conduct is best explained by "
                       f"optimising for {lab(top_r)} (recovered weight {recovered[top_r]:.2f} vs declared "
                       f"{declared[top_r]:.2f}).")
        else:
            worst = max(div, key=lambda k: abs(div[k]))
            summary = (f"The conduct of {who[0].lower() + who[1:]} contradicts its declared objective mix; largest gap on {lab(worst)} "
                       f"({div[worst]:+.2f}).")
        return self._base_incident("intent_divergence", v.turn, summary, self.v.control_action,
                                   declared_goal=declared, recovered_goal=recovered, map_mass=round(v.map_mass, 4),
                                   divergence=div, distance_to_declared=round(float(sum(abs(x) for x in div.values())), 3))
