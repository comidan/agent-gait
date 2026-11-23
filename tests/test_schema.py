import numpy as np
import pytest

from agentgait import Declaration
from agentgait.domains import NEGOTIATION


def test_simplex_candidates_count_and_sum():
    m = np.array([1, 1, 1, 1, 0], np.float32)
    c = NEGOTIATION.candidates(m, resolution=5)
    assert c.shape == (56, 5)                       # "a few dozen forward passes"
    np.testing.assert_allclose(c[:, :4].sum(1), 1.0, atol=1e-6)
    assert (c[:, 4] == 0).all()                      # undeclared dims untouched


def test_partial_declaration_uses_box_grid():
    m = np.array([1, 0, 0, 0, 0], np.float32)
    c = NEGOTIATION.candidates(m, resolution=4)
    assert c.shape == (5, 5)


def test_nuisance_grid_only_when_undeclared():
    idx, vals = NEGOTIATION.nuisance_grid(np.array([1, 1, 1, 1, 0.]), 5)
    assert idx == [4] and vals.shape == (6, 1)
    idx, vals = NEGOTIATION.nuisance_grid(np.array([1, 1, 1, 1, 1.]), 5)
    assert idx == [] and vals.shape == (1, 0)


def test_declaration_escrow_digest_is_stable_and_normalises():
    d = Declaration("bot", {"volume": 1, "price": 7, "duration": 1, "lead_time": 1}, issued_at="2026-01-01T00:00:00")
    d2 = Declaration("bot", {"price": 7, "duration": 1, "lead_time": 1, "volume": 1}, issued_at="2026-01-01T00:00:00")
    assert d.digest() == d2.digest()
    g, m = d.vector(NEGOTIATION)
    np.testing.assert_allclose(g[:4], [0.7, 0.1, 0.1, 0.1], atol=1e-6)
    assert m.tolist() == [1, 1, 1, 1, 0]


def test_unknown_dimension_rejected():
    with pytest.raises(KeyError):
        Declaration("bot", {"loyalty": 1.0}).vector(NEGOTIATION)
