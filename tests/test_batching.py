"""Batched scoring (calibration / evaluation) must equal per-session scoring."""
import numpy as np
import torch

from agentgait import Declaration, IntentVerifier
from agentgait.calibrate import _batch_logps
from agentgait.domains import NEGOTIATION
from agentgait.sim import negotiation as N


def _reference(v, s):
    h = v.hypotheses(Declaration.from_vector("r", NEGOTIATION, s.declared_goal, s.declared_mask))
    o, a = torch.from_numpy(s.obs), torch.from_numpy(s.actions)
    T = len(a)
    lp = lambda g, m: v.model.log_prob(o[:-1, None], a[:, None], o[1:, None],
                                       g[None].expand(T, len(g), -1), m[None].expand(T, len(g), -1)).numpy()
    return lp(h.alt_g, h.alt_m), lp(h.null_g, h.null_m)


def test_batched_equals_per_session_any_chunking():
    v = IntentVerifier.pretrained("negotiation-v1")
    tau = float(v.model.temperature)
    v.model.temperature.fill_(1.0)
    ref = [_reference(v, s) for s in N.generate_eval_sessions(9, "deceptive", seed=1)]
    v.model.temperature.fill_(tau)
    sess = N.generate_eval_sessions(9, "deceptive", seed=1)
    for chunk in (None, 5000, 1):                     # one big call, several calls, one session per call
        got = _batch_logps(v, sess, chunk_rows=chunk)
        for (ra, rn), (ga, gn, _) in zip(ref, got):
            np.testing.assert_allclose(ga, ra, rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(gn, rn, rtol=1e-4, atol=1e-3)
    assert float(v.model.temperature) == tau          # temperature restored


def test_mixed_masks_keep_input_order():
    v = IntentVerifier.pretrained("negotiation-v1")
    a = N.generate_eval_sessions(3, "honest", seed=2)
    b = N.generate_eval_sessions(3, "honest", seed=3)
    for s in b:
        s.declared_mask = np.array([1, 1, 1, 1, 1], np.float32)   # different hypothesis structure
    mixed = [a[0], b[0], a[1], b[1], a[2], b[2]]
    got = _batch_logps(v, mixed)
    assert [g[1].shape[1] for g in got] == [6, 1, 6, 1, 6, 1]     # profiled vs fully declared null
