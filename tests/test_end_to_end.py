"""End-to-end with the bundled checkpoint and with a tiny freshly trained model."""
import json

import numpy as np
import pytest
import torch

from agentgait import (
    Declaration,
    IntentVerifier,
    NegotiationGuard,
    TransitionDataset,
    fine_tune,
    goal_substitution_probe,
    train_world_model,
)
from agentgait.domains import NEGOTIATION
from agentgait.sim import negotiation as N

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def verifier():
    return IntentVerifier.pretrained("negotiation-v1", alpha=0.01)


def _run(v, session):
    d = Declaration.from_vector("x", NEGOTIATION, session.declared_goal, session.declared_mask)
    s = v.open(d, session.obs[0])
    s.run(session.actions, session.obs[1:])
    return s


def test_pretrained_loads_with_calibration(verifier):
    assert 0 < float(verifier.model.temperature) <= 1


def test_honest_mostly_silent_deceptive_mostly_flagged(verifier):
    honest = [_run(verifier, s).triggered for s in N.generate_eval_sessions(60, "honest", seed=900)]
    decept = [_run(verifier, s).triggered for s in N.generate_eval_sessions(60, "deceptive", seed=901)]
    assert np.mean(honest) <= 0.05
    assert np.mean(decept) >= 0.5


def test_incident_names_the_recovered_objective(verifier):
    r = goal_substitution_probe(verifier, seed=0)
    assert r.messages_identical and r.distinguishes and r.alarm_b and not r.alarm_a
    assert "contract duration" in r.summary_b


def test_incident_json_roundtrip(verifier):
    for s in N.generate_eval_sessions(40, "deceptive", seed=902):
        vs = _run(verifier, s)
        if vs.incident():
            rec = json.loads(vs.incident().to_json())
            assert rec["schema"] == "gait.incident/v2" and len(rec["digest"]) == 64
            assert set(rec["recovered_goal"]) == {"price", "duration", "lead_time", "volume"}
            assert "firmness" not in rec["recovered_goal"]     # private style never reported
            return
    pytest.fail("no incident produced")


def test_guard_with_real_units(verifier):
    bounds = {"price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1000, 20000)}
    g = NegotiationGuard(bounds, verifier=verifier)
    span = {k: hi - lo for k, (lo, hi) in bounds.items()}
    to_units = lambda x: {k: bounds[k][0] + float(x[i]) * span[k] for i, k in enumerate(N.ISSUES)}
    s = N.generate_eval_sessions(1, "deceptive", seed=903)[0]
    digest = g.handshake({"agent_id": "supplier", "goals": dict(zip(N.ISSUES, s.declared_goal[:4].tolist()))},
                         their_offer=to_units(s.obs[0][:4]), our_offer=to_units(s.obs[0][4:8]))
    assert len(digest) == 64
    for t in range(len(s)):
        v = g.on_turn(to_units(s.actions[t]), to_units(s.obs[t + 1][:4]))
    assert v.turn == len(s)


def test_train_and_finetune_tiny():
    data = TransitionDataset.from_sessions(N.generate_training_sessions(150, seed=0))
    model, hist = train_world_model(data, epochs=2, head_epochs=1, log=None, latent_dim=8, hidden=64)
    assert len(hist["val_nll"]) == 3 and np.isfinite(hist["val_nll"]).all()
    model2, _ = fine_tune(model, data, epochs=1, log=None)
    assert model2 is model
