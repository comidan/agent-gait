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

    The running posterior pi_t over alternatives is the inverse-planning track; its
    argmax / mean is g*.
    """

    def __init__(self, n_alternatives: int, n_null: int = 1, alpha: float = 0.01,
                 prior: np.ndarray | None = None):
        self.alpha = alpha
        self.log_post = (np.full(n_alternatives, -math.log(n_alternatives)) if prior is None
                         else np.log(np.asarray(prior, float) / np.sum(prior)))
        self.log_num = 0.0
        self.null_ll = np.zeros(n_null)
        self.log_evidence = 0.0
        self.max_log_evidence = 0.0
        self.t = 0

    @property
    def threshold(self) -> float:
        return math.log(1.0 / self.alpha)

    @property
    def posterior(self) -> np.ndarray:
        return np.exp(self.log_post)

    @property
    def triggered(self) -> bool:
        return self.max_log_evidence >= self.threshold

    def update(self, logp_alternatives: np.ndarray, logp_null) -> float:
        joint = self.log_post + logp_alternatives
        log_pred = _logsumexp(joint)
        self.log_post = joint - log_pred
        self.log_num += log_pred
        self.null_ll = self.null_ll + np.atleast_1d(np.asarray(logp_null, float))
        prev = self.log_evidence
        self.log_evidence = self.log_num - float(self.null_ll.max())
        self.max_log_evidence = max(self.max_log_evidence, self.log_evidence)
        self.t += 1
        return self.log_evidence - prev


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
