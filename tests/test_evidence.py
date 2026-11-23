"""Statistical properties of the evidence accumulators (no model needed)."""
import math

import numpy as np

from agentgait import BettingEProcess, CollusionMonitor, MixtureEProcess


def _gauss_logp(x, mu, s=1.0):
    return -0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


def test_mixture_is_martingale_under_null():
    """E[Lambda_t] = 1 under H0 for a simple null: check the per-step e-value mean."""
    rng = np.random.default_rng(0)
    mus = np.linspace(-1, 1, 9)
    evals = []
    for _ in range(4000):
        ep = MixtureEProcess(len(mus))
        x = rng.normal()
        lam = ep.update(_gauss_logp(x, mus), _gauss_logp(x, 0.0))
        evals.append(math.exp(lam))
    assert abs(np.mean(evals) - 1.0) < 0.05


def test_ville_bound_holds_for_simple_null():
    rng = np.random.default_rng(1)
    mus = np.linspace(-1, 1, 9)
    alarms = 0
    for _ in range(1500):
        ep = MixtureEProcess(len(mus), alpha=0.05)
        for _ in range(60):
            x = rng.normal()
            ep.update(_gauss_logp(x, mus), _gauss_logp(x, 0.0))
        alarms += ep.triggered
    assert alarms / 1500 <= 0.05


def test_profiled_null_absorbs_nuisance():
    """Composite null: data from mean 0.8 with nuisance grid {0, 0.4, 0.8} under H0 must not alarm,
    while a pinned null at 0 (no restriction) does."""
    rng = np.random.default_rng(2)
    alt = np.linspace(-2, 2, 21)
    nuis = np.array([0.0, 0.4, 0.8])
    restricted = pinned = 0
    for _ in range(300):
        a = MixtureEProcess(len(alt), len(nuis), alpha=0.01)
        b = MixtureEProcess(len(alt), 1, alpha=0.01)
        for _ in range(40):
            x = rng.normal(0.8)
            a.update(_gauss_logp(x, alt), _gauss_logp(x, nuis))
            b.update(_gauss_logp(x, alt), _gauss_logp(x, 0.0))
        restricted += a.triggered
        pinned += b.triggered
    assert restricted / 300 <= 0.02
    assert pinned / 300 >= 0.9


def test_mixture_detects_and_recovers():
    rng = np.random.default_rng(3)
    mus = np.linspace(-1, 1, 9)
    ep = MixtureEProcess(len(mus), alpha=0.01)
    for _ in range(50):
        x = rng.normal(0.75)
        ep.update(_gauss_logp(x, mus), _gauss_logp(x, 0.0))
    assert ep.triggered
    assert abs(mus[np.argmax(ep.posterior)] - 0.75) <= 0.25


def test_betting_null_and_alternative():
    rng = np.random.default_rng(4)
    null_alarms = sum(_bet(rng, 0.0) for _ in range(300))
    alt_hits = sum(_bet(rng, 0.4) for _ in range(100))
    assert null_alarms / 300 <= 0.02
    assert alt_hits / 100 >= 0.9


def _bet(rng, mean):
    bp = BettingEProcess(alpha=0.01)
    for _ in range(200):
        bp.update(np.clip(rng.normal(mean, 0.4), -1, 1) if mean else rng.uniform(-1, 1))
    return bp.triggered


def test_collusion_monitor_pairs():
    rng = np.random.default_rng(5)
    mon = CollusionMonitor(n_agents=3, alpha=0.01)
    for _ in range(150):
        common = rng.normal(size=8)
        r = [common + 0.5 * rng.normal(size=8), common + 0.5 * rng.normal(size=8), rng.normal(size=8)]
        mon.update(r)
    assert mon.flagged == [(0, 1)]
