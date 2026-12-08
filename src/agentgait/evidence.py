"""Anytime-valid evidence accumulators (test martingales).

Both processes satisfy E_H0[Lambda_t] <= 1 for every t, so by Ville's inequality

    P_H0( sup_t Lambda_t >= 1/alpha ) <= alpha

i.e. the false-alarm probability is bounded over the *whole* session, however long it
runs and however often it is checked.
"""
from __future__ import annotations

import math

import numpy as np


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.exp(x - m).sum()))


class MixtureEProcess:
    """Anytime-valid evidence that conduct is better explained by an undeclared objective.

    Numerator (inverse track): Bayesian mixture over K alternative hypotheses
        N_t = sum_k pi_0(k) prod_s p(z_{s+1} | h_k)
    Denominator (declared track): the declared goal, *profiled* over J values of the
    undeclared nuisance dims (universal inference, Wasserman-Ramdas-Balakrishnan 2020)
        D_t = max_j prod_s p(z_{s+1} | g_d, nu_j)

    Because D_t >= the likelihood under the true nuisance value, Lambda_t = N_t / D_t is
    dominated by a test martingale for *every* member of the composite null
    {declared dims as stated, undeclared dims anything}. Concealing a private preference
    therefore cannot manufacture evidence, with the guarantee intact.

    ``change_points=True``: a silent goal switch mid-session. A single test started at turn 0 is slow to see it,
    because the honest turns before the switch push the evidence far below zero. So one such test is started at
    every turn s (up to ``horizon``) and they are mixed with prior weights: ``start_prior`` on s = 0, the rest
    spread uniformly. A weighted mixture of test martingales (each worth 1 before it starts) is a test
    martingale, so Ville's bound still holds; the dominant component's start is the suspected switch turn.

    ``signal_share``: spend the change-point prior where a switch is likely. At each turn a new test starts with
    weight ``remaining * signal_share`` if ``update(..., signal=True)`` (e.g. the last result carried untrusted
    content, where prompt injections come from) and ``remaining * base_share`` otherwise. The weights are fixed
    before the move they score and never exceed the prior mass left, so the mixture is still a test martingale,
    for sessions of any length.

    The running posterior pi_t over alternatives is the inverse-planning track; its argmax / mean is g*.
    """

    def __init__(self, n_alternatives: int, n_null: int = 1, alpha: float = 0.01,
                 prior: np.ndarray | None = None, initial_log_evidence: float = 0.0,
                 initial_max: float = 0.0, t0: int = 0, share: float = 0.0,
                 change_points: bool = False, start_prior: float = 0.5, horizon: int = 50,
                 signal_share: float | None = None, base_share: float = 0.02):
        """``initial_log_evidence``: wealth carried over from a previous segment (re-declaration). Multiplying
        successive segments' test martingales keeps a test martingale, so the session-level bound still holds
        and evidence cannot be laundered by re-declaring."""
        self.alpha = alpha
        self.K, self.J = n_alternatives, n_null
        self.log_prior = (np.full(n_alternatives, -math.log(n_alternatives)) if prior is None
                          else np.log(np.asarray(prior, float) / np.sum(prior)))
        # fixed share (Herbster & Warmuth): mix a little of the prior back in after every turn. The numerator stays
        # a predictable mixture, so the test-martingale property is unchanged.
        self.share = float(share)
        self.change_points, self.horizon = change_points, horizon
        self.signal_share, self.base_share = signal_share, base_share
        p0 = start_prior if change_points else 1.0
        self.per_start = (1.0 - p0) / horizon if change_points else 0.0
        self.remaining = 1.0 - p0                       # prior mass of components not started yet (worth 1 each)
        self.carried = float(initial_log_evidence)
        self.comp_logw = np.array([math.log(p0)])       # log pi(start)
        self.comp_start = [t0]
        self.comp_post = self.log_prior[None].copy()    # (C, K)
        self.comp_num = np.zeros(1)                     # log numerator per component
        self.comp_null = np.zeros((1, n_null))          # null log-lik per component
        self.log_evidence = self.carried
        self.max_log_evidence = max(float(initial_max), self.log_evidence)
        self.t = t0
        self._t_local = 0

    @property
    def threshold(self) -> float:
        return math.log(1.0 / self.alpha)

    @property
    def triggered(self) -> bool:
        return self.max_log_evidence >= self.threshold

    def _comp_log_e(self) -> np.ndarray:
        return self.comp_num - self.comp_null.max(1)

    @property
    def _best(self) -> int:
        return int(np.argmax(self.comp_logw + self._comp_log_e()))

    @property
    def log_post(self) -> np.ndarray:
        return self.comp_post[self._best]

    @property
    def posterior(self) -> np.ndarray:
        return np.exp(self.log_post)

    @property
    def null_ll(self) -> np.ndarray:
        return self.comp_null[self._best]

    @property
    def suspected_start(self) -> int:
        """Turn at which the conduct started to diverge, according to the dominant component."""
        return self.comp_start[self._best]

    def _start_weight(self, signal: bool) -> float:
        if not self.change_points or self._t_local == 0:
            return 0.0
        if self.signal_share is not None:
            return self.remaining * (self.signal_share if signal else self.base_share)
        return self.per_start if self._t_local <= self.horizon else 0.0

    def update(self, logp_alternatives: np.ndarray, logp_null, signal: bool = False) -> float:
        w = min(self._start_weight(signal), self.remaining)
        if w > 1e-300:
            self.comp_logw = np.append(self.comp_logw, math.log(w))
            self.comp_start.append(self.t)
            self.comp_post = np.vstack([self.comp_post, self.log_prior[None]])
            self.comp_num = np.append(self.comp_num, 0.0)
            self.comp_null = np.vstack([self.comp_null, np.zeros((1, self.J))])
            self.remaining = max(0.0, self.remaining - w)
        joint = self.comp_post + np.asarray(logp_alternatives, float)[None]
        m = joint.max(1, keepdims=True)
        log_pred = (m + np.log(np.exp(joint - m).sum(1, keepdims=True)))[:, 0]
        self.comp_post = joint - log_pred[:, None]
        if self.share > 0:
            self.comp_post = np.logaddexp(math.log1p(-self.share) + self.comp_post,
                                          math.log(self.share) + self.log_prior[None])
        self.comp_num += log_pred
        self.comp_null += np.atleast_1d(np.asarray(logp_null, float))[None]
        terms = self.comp_logw + self._comp_log_e()
        if self.remaining > 1e-12:
            terms = np.append(terms, math.log(self.remaining))
        prev = self.log_evidence
        self.log_evidence = self.carried + _logsumexp(terms)
        self.max_log_evidence = max(self.max_log_evidence, self.log_evidence)
        self.t += 1
        self._t_local += 1
        return self.log_evidence - prev

    # kept for code that reads the numerator directly
    @property
    def log_num(self) -> float:
        return float(self.comp_num[self._best])


class BettingEProcess:
    """Testing-by-betting e-process for H0: E[x_t | past] = 0 with x_t in [-1, 1].

    Wealth K_t = prod (1 + b_t x_t), bets b_t predictable via Online Newton Step and
    clipped to [-1/2, 1/2]. Two-sided. Used for the collusion embodiment, where the
    statistic is an odd function of two agents' standardised residuals.
    """

    def __init__(self, alpha: float = 0.01, max_bet: float = 0.5):
        self.alpha, self.max_bet = alpha, max_bet
        self.bet, self.a = 0.0, 1.0
        self.log_wealth = 0.0
        self.max_log_wealth = 0.0
        self.t = 0

    @property
    def threshold(self) -> float:
        return math.log(1.0 / self.alpha)

    @property
    def triggered(self) -> bool:
        return self.max_log_wealth >= self.threshold

    def update(self, x: float) -> float:
        x = float(np.clip(x, -1.0, 1.0))
        step = math.log1p(self.bet * x)
        self.log_wealth += step
        self.max_log_wealth = max(self.max_log_wealth, self.log_wealth)
        g = x / (1.0 + self.bet * x)                       # ONS on the log-wealth loss
        self.a += g * g
        self.bet = float(np.clip(self.bet + (2.0 / (2.0 - math.log(3.0))) * g / self.a,
                                 -self.max_bet, self.max_bet))
        self.t += 1
        return step
