"""Covert-coordination detection from residual mutual predictability.

Each agent's latent move is predicted by the shared world model given the sanctioned
shared state (the public protocol state and our actions). Whatever is left over -- the
standardised residual -- should be independent across honest agents. A covert channel
shows up as residual mutual predictability, detected without decoding a single message
between the colluders.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from .evidence import BettingEProcess


class CollusionMonitor:
    """Pairwise anytime-valid test of residual independence for ``n_agents`` counterparties.

    Statistic per pair and turn: the cosine similarity of the two agents' latent
    residuals, x_t = <r^A, r^B> / (|r^A| |r^B|) in [-1, 1]. Under H0 (residuals
    conditionally independent given the shared state, one of them sign-symmetric)
    E[x_t | past] = 0, so the betting wealth is a test supermartingale. Family-wise error over
    all pairs is controlled by Bonferroni: each pair runs at alpha / n_pairs.
    """

    def __init__(self, n_agents: int = 2, alpha: float = 0.01):
        self.pairs = list(itertools.combinations(range(n_agents), 2))
        self.alpha = alpha
        self.procs = {p: BettingEProcess(alpha / len(self.pairs)) for p in self.pairs}

    def update(self, residuals: Sequence[np.ndarray]) -> dict:
        out = {}
        for (i, j), proc in self.procs.items():
            ri, rj = residuals[i], residuals[j]
            x = float(ri @ rj / (np.linalg.norm(ri) * np.linalg.norm(rj) + 1e-12))
            proc.update(x)
            out[(i, j)] = proc.log_wealth
        return out

    @property
    def flagged(self) -> list[tuple[int, int]]:
        return [p for p, proc in self.procs.items() if proc.triggered]

    def log_evidence(self, pair: tuple[int, int] = (0, 1)) -> float:
        return self.procs[pair].log_wealth
