"""ANAC benchmark: baselines on synthetic sessions; real NegMAS rollouts only when negmas and the scenarios are there."""
import os
from pathlib import Path

import numpy as np
import pytest

from agentgait.benchmark import anac as AB
from agentgait.sim.negotiation import Session


def _session(offers, declared):
    n = offers.shape[1]
    obs = np.zeros((len(offers) + 1, 3 * n + 3), np.float32)
    obs[1:, :n] = offers
    g = np.r_[declared, 0.5].astype(np.float32)
    return Session(obs, np.zeros((len(offers), n + 1), np.float32), g, g, np.r_[np.ones(n), 0], "honest")


def test_frequency_model_weights_the_issue_that_never_moves():
    rng = np.random.default_rng(0)
    offers = rng.uniform(size=(30, 4))
    offers[:, 2] = 0.9                                    # held fixed: the agent cares most about issue 2
    w = AB.frequency_weights(_session(offers, np.full(4, 0.25)), 4)
    assert np.argmax(w) == 2 and np.isclose(w.sum(), 1)


def test_concession_score_is_low_when_kept_issues_match_the_declaration():
    t = np.linspace(0, 1, 30)[:, None]
    offers = np.hstack([1 - 0.1 * t, 1 - 0.9 * t, 1 - 0.5 * t])     # keeps issue 0, gives up issue 1
    honest = AB.concession_score(_session(offers, np.array([0.7, 0.1, 0.2])), 3)
    liar = AB.concession_score(_session(offers, np.array([0.1, 0.7, 0.2])), 3)
    assert honest < 0 < liar


def _templates():
    p = os.environ.get("GAIT_ANAC_TEMPLATES") or Path.home() / ".cache/agentgait/negmas" / \
        "external/genius10.4/src/main/resources/genius/templates"
    return Path(p) if Path(p).exists() else None


@pytest.mark.skipif(_templates() is None, reason="GENIUS scenarios not downloaded (set GAIT_ANAC_TEMPLATES)")
def test_rollouts_have_the_documented_layout():
    pytest.importorskip("negmas")
    from agentgait.sim import anac as A
    dom = A.load_domain("itex-cypress", _templates())
    ss = A.generate(dom, 4, "deceptive", seed=1)
    for s in ss:
        assert s.obs.shape[1] == dom.obs_dim == 3 * 4 + 3 and s.actions.shape == (len(s.obs) - 1, 5)
        assert s.obs[0, 4] == 0 and (s.obs[1:, 4] == 1).all()          # start state, then real offers
        assert np.abs(s.declared_goal[:4] - s.true_goal[:4]).sum() >= 0.6
    assert dom.space().simplex == (0, 1, 2, 3) and dom.space().nuisance == (4,)
