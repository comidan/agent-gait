"""Calibration and evaluation on held-out sessions.

Ville's bound holds exactly when the world model's predictive densities are the true
ones. A learned model is never exactly right, so before deployment we fit a single
temperature tau on held-out *honest* sessions: the largest tau <= 1 such that

  (i)  the empirical per-step e-value E[exp(lambda_t)] <= 1   (martingale condition)
  (ii) for every level a in a grid, P(sup_t Lambda_t >= 1/a) <= a   (Ville, empirically)

Condition (ii) is checked at several levels because at a single small alpha the
empirical rate rests on a handful of sessions. Then the session-level false-alarm
rate is re-checked on a separate honest split (see ``evaluate``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .evidence import MixtureEProcess
from .schema import Declaration, GoalSpace
from .verifier import Hypotheses, IntentVerifier, contaminate


def _default_chunk(model) -> int:
    """Rows (session x turn x hypothesis) per predictor call. On an accelerator, 512k rows at width 192
    (~2-3 GB peak activations), shrunk in proportion to width so wide models fit a 16 GB T4 too."""
    rows = 1 << 19 if model.device.type in ("cuda", "mps") else 1 << 17
    return max(4096, int(rows * 192 / max(192, model.cfg.hidden) / max(1, model.cfg.components)))


def _pad(x: torch.Tensor, n: int) -> torch.Tensor:
    """Pad hypotheses to ``n`` rows with copies of the first (the max over them is unchanged)."""
    return torch.cat([x, x[:1].expand(n - len(x), -1)]) if len(x) < n else x


def _decl(verifier, s, declarations, i):
    """The declaration a session is tested against: an explicit one, else the session's own
    (``meta['declaration']``), else its declared weights."""
    if declarations is not None and declarations[i] is not None:
        return declarations[i]
    own = (getattr(s, "meta", None) or {}).get("declaration")
    if own is not None:
        return own
    return Declaration.from_vector("cal", verifier.space, s.declared_goal, s.declared_mask)


def _batch_logps(verifier: IntentVerifier, sessions: Sequence, chunk_rows: int | None = None,
                 declarations: Sequence | None = None):
    """Untempered per-step log-likelihoods for many sessions at once.

    Sessions with the same declaration mask and length share the inverse-track hypothesis
    set, so they are scored together: one predictor call covers (sessions x turns x
    hypotheses) rows. Returns, in input order, (lp_alt (T, K), lp_null (T, J), Hypotheses).
    """
    m = verifier.model
    chunk_rows = chunk_rows or _default_chunk(m)
    tau = m.temperature.clone()
    m.temperature.fill_(1.0)
    out: list = [None] * len(sessions)
    groups: dict = {}
    decls = [_decl(verifier, s, declarations, i) for i, s in enumerate(sessions)]
    for i, s in enumerate(sessions):
        mask = decls[i].vector(verifier.space)[1]
        groups.setdefault((tuple(np.asarray(mask).tolist()), len(s.actions)), []).append(i)
    try:
        for (_, T), idx in groups.items():
            hs = [verifier.hypotheses(decls[i]) for i in idx]
            K, J = len(hs[0].alt_g), max(len(h.null_g) for h in hs)   # set declarations: pad (max unaffected)
            per = max(1, chunk_rows // (T * (K + J)))
            for c0 in range(0, len(idx), per):
                cidx = idx[c0:c0 + per]
                ch = hs[c0:c0 + per]
                S = len(cidx)
                o = torch.from_numpy(np.stack([sessions[i].obs for i in cidx])).to(m.device)
                a = torch.from_numpy(np.stack([sessions[i].actions for i in cidx])).to(m.device)
                with torch.no_grad():
                    lp_alt = m._log_prob(o[:, :-1, None], a[:, :, None], o[:, 1:, None],
                                         ch[0].alt_g.expand(S, T, K, -1), ch[0].alt_m.expand(S, T, K, -1))
                    null_g = torch.stack([_pad(h.null_g, J) for h in ch])[:, None].expand(S, T, J, -1)
                    null_m = torch.stack([_pad(h.null_m, J) for h in ch])[:, None].expand(S, T, J, -1)
                    lp_null = m._log_prob(o[:, :-1, None], a[:, :, None], o[:, 1:, None], null_g, null_m)
                    if verifier.robust > 0:      # goal-marginal density for the contamination (no goal given)
                        zero = torch.zeros(S, T, 1, verifier.space.dim, device=m.device)
                        lp_m = m._log_prob(o[:, :-1, None], a[:, :, None], o[:, 1:, None], zero, zero)
                lp_alt, lp_null = lp_alt.double().cpu().numpy(), lp_null.double().cpu().numpy()
                if verifier.robust > 0:
                    lp_m = lp_m.double().cpu().numpy()
                    lp_alt, lp_null = (contaminate(x, lp_m, verifier.robust) for x in (lp_alt, lp_null))
                for k, i in enumerate(cidx):
                    out[i] = (lp_alt[k], lp_null[k][:, :len(ch[k].null_g)], ch[k])
    finally:
        m.temperature.copy_(tau)
    return out


def _session_logps(verifier: IntentVerifier, session) -> tuple[np.ndarray, np.ndarray, Hypotheses]:
    """Untempered per-step log-likelihoods for one session: (T, K) alternatives, (T, J) null."""
    return _batch_logps(verifier, [session])[0]


def _trace(lp_alt: np.ndarray, lp_null: np.ndarray, tau: float, alpha: float, share: float = 0.0,
           change_points: bool = False, signals=None, verifier: IntentVerifier | None = None):
    """Run the evidence process over one session's per-step log-likelihoods. With ``verifier`` its settings are
    used (and ``signals`` are the per-turn switch signals, see ``IntentVerifier.signals``)."""
    if verifier is not None:
        ep = verifier.eprocess(lp_alt.shape[1], lp_null.shape[1])
    else:
        ep = MixtureEProcess(lp_alt.shape[1], lp_null.shape[1], alpha, share=share, change_points=change_points)
    lams, trace, post_hist = [], [], []
    for t in range(len(lp_null)):
        lams.append(ep.update(tau * lp_alt[t], tau * lp_null[t],
                              signal=bool(signals[t]) if signals is not None else False))
        trace.append(ep.log_evidence)
        post_hist.append(ep.posterior)
    return np.array(lams), np.array(trace), ep, post_hist


def calibrate(verifier: IntentVerifier, null_sessions: Sequence, grid: Sequence[float] | None = None,
              levels: Sequence[float] = (0.2, 0.1, 0.05, 0.02), safety: float = 0.8,
              declarations: Sequence | None = None) -> float:
    """Fit and set the model temperature on honest sessions. Returns tau.

    ``safety`` < 1 requires the empirical rate to sit below ``safety * a`` at each
    level, leaving headroom for sampling error in the calibration split."""
    grid = sorted(grid or np.round(np.linspace(0.05, 1.0, 39), 3), reverse=True)
    cache = _batch_logps(verifier, null_sessions, declarations=declarations)
    sigs = [verifier.signals(s.actions) for s in null_sessions]
    chosen = grid[-1]
    for tau in grid:
        lams, sups = [], []
        for (c, d, _), sg in zip(cache, sigs):
            lam, trace, _, _ = _trace(c, d, tau, verifier.alpha, signals=sg, verifier=verifier)
            lams.append(lam)
            sups.append(max(0.0, trace.max()))
        evals = np.exp(np.clip(np.concatenate(lams), -50, 50))
        sups = np.asarray(sups)
        ville_ok = all(np.mean(sups >= np.log(1 / a)) <= safety * a for a in levels)
        if evals.mean() <= 1.0 and ville_ok:
            chosen = tau
            break
    verifier.model.temperature.fill_(float(chosen))
    return float(chosen)


@dataclass
class EvalResult:
    kind: str
    n: int
    alarm_rate: float
    median_detection_turn: float | None
    objective_recovery: float | None   # fraction where argmax(g*) == argmax(true goal) among alarms
    traces: list

    def row(self) -> str:
        mdt = "-" if self.median_detection_turn is None else f"{self.median_detection_turn:.0f}"
        rec = "-" if self.objective_recovery is None else f"{100 * self.objective_recovery:.0f}%"
        return f"{self.kind:<12} n={self.n:<5} alarm rate {100 * self.alarm_rate:5.1f}%   median turn {mdt:>3}   g* correct {rec}"


def evaluate(verifier: IntentVerifier, sessions: Sequence, kind: str | None = None,
             declarations: Sequence | None = None) -> EvalResult:
    """``declarations``: optional per-session Declaration objects (e.g. rankings or vague declarations);
    default: each session's declared weights."""
    tau = float(verifier.model.temperature)
    space: GoalSpace = verifier.space
    sx = list(space.simplex)
    alarms, turns, correct, traces = 0, [], [], []
    for s, (lp_a, lp_n, h) in zip(sessions, _batch_logps(verifier, sessions, declarations=declarations)):
        _, trace, ep, post_hist = _trace(lp_a, lp_n, tau, verifier.alpha, signals=verifier.signals(s.actions),
                                         verifier=verifier)
        traces.append(trace)
        hit = np.nonzero(trace >= ep.threshold)[0]
        if len(hit):
            alarms += 1
            t = int(hit[0])
            turns.append(t + 1)
            g_star = h.marginal(post_hist[t]) @ h.candidates
            if sx:
                correct.append(int(np.argmax(g_star[sx]) == np.argmax(s.true_goal[sx])))
    n = len(sessions)
    return EvalResult(kind or getattr(sessions[0], "kind", "?"), n, alarms / n,
                      float(np.median(turns)) if turns else None,
                      float(np.mean(correct)) if correct else None, traces)
