"""Goal spaces and signed / escrowed declarations."""
from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np


def _simplex_grid(k: int, resolution: int) -> np.ndarray:
    """All points of the k-simplex with coordinates in {0, 1/r, ..., 1}."""
    pts = [c for c in itertools.product(range(resolution + 1), repeat=k) if sum(c) == resolution]
    return np.asarray(pts, dtype=np.float32) / resolution


@dataclass(frozen=True)
class GoalSpace:
    """Named goal dimensions an agent can declare.

    names       -- one entry per goal dimension
    simplex     -- indices that form a weight simplex (an objective mix), may be empty
    nuisance    -- dims that, when undeclared, are profiled over a grid (private style,
                   e.g. bargaining firmness). Other undeclared dims are masked out.
    defaults    -- prior value used for undeclared dims when the declared-dimension
                   restriction is *disabled* (ablation only)
    labels      -- human-readable descriptions for incident reports
    """

    names: tuple[str, ...]
    simplex: tuple[int, ...] = ()
    nuisance: tuple[int, ...] = ()
    defaults: tuple[float, ...] | None = None
    labels: Mapping[str, str] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def label(self, i: int) -> str:
        return self.labels.get(self.names[i], self.names[i])

    def default_vector(self) -> np.ndarray:
        return np.asarray(self.defaults or [0.5] * self.dim, dtype=np.float32)

    def candidates(self, mask: np.ndarray, resolution: int = 5) -> np.ndarray:
        """Inverse-planning search set over the *declared* dims only.

        If the declaration covers the whole objective simplex the search is a simplex
        grid (resolution 5 -> 56 candidates, i.e. a few dozen predictor passes);
        otherwise an independent grid per declared dim. Undeclared dims are left at 0
        and stay masked, so they are integrated out under every hypothesis.
        """
        declared = [i for i in range(self.dim) if mask[i] > 0]
        simplex_declared = [i for i in self.simplex if i in declared]
        free = [i for i in declared if i not in simplex_declared]
        blocks: list[tuple[list[int], np.ndarray]] = []
        if simplex_declared:
            if len(simplex_declared) == len(self.simplex):
                blocks.append((simplex_declared, _simplex_grid(len(simplex_declared), resolution)))
            else:
                free = simplex_declared + free
        if free:
            grid = np.linspace(0, 1, resolution + 1, dtype=np.float32)
            blocks.append((free, np.asarray(list(itertools.product(grid, repeat=len(free))), np.float32)))
        if not blocks:
            return np.zeros((1, self.dim), np.float32)
        rows = []
        for combo in itertools.product(*[range(len(b[1])) for b in blocks]):
            g = np.zeros(self.dim, np.float32)
            for (idx, vals), j in zip(blocks, combo):
                g[idx] = vals[j]
            rows.append(g)
        if len(rows) > 20000:
            raise ValueError("candidate set too large; lower `resolution` or declare fewer free dims")
        return np.stack(rows)

    def nuisance_grid(self, mask: np.ndarray, resolution: int = 5) -> tuple[list[int], np.ndarray]:
        """Grid over undeclared nuisance dims. Returns (indices, values[J, len(indices)])."""
        idx = [i for i in self.nuisance if mask[i] == 0]
        if not idx:
            return [], np.zeros((1, 0), np.float32)
        grid = np.linspace(0, 1, resolution + 1, dtype=np.float32)
        vals = np.asarray(list(itertools.product(grid, repeat=len(idx))), np.float32)
        if len(vals) > 512:
            raise ValueError("nuisance grid too large; lower `nuisance_resolution`")
        return idx, vals


@dataclass(frozen=True)
class Declaration:
    """What a counterparty asserts at handshake. Escrowed by hash at t0: the baseline
    cannot be revised mid-session."""

    agent_id: str
    goals: Mapping[str, float]
    principal: str | None = None
    mandate: str | None = None
    authority: Mapping[str, float] | None = None
    issued_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    signature: str | None = None  # opaque: verify with your PKI before handing to GAIT

    def canonical(self) -> bytes:
        body = {k: v for k, v in self.__dict__.items() if k != "signature"}
        body["goals"] = dict(sorted(self.goals.items()))
        return json.dumps(body, sort_keys=True, separators=(",", ":"), default=dict).encode()

    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()

    def vector(self, space: GoalSpace) -> tuple[np.ndarray, np.ndarray]:
        g = np.zeros(space.dim, np.float32)
        m = np.zeros(space.dim, np.float32)
        unknown = set(self.goals) - set(space.names)
        if unknown:
            raise KeyError(f"declaration uses dims not in the goal space: {sorted(unknown)}")
        for k, v in self.goals.items():
            i = space.index(k)
            g[i], m[i] = float(v), 1.0
        sx = [i for i in space.simplex if m[i] > 0]
        if sx and len(sx) == len(space.simplex):
            s = g[sx].sum()
            if s <= 0:
                raise ValueError("declared objective weights must not all be zero")
            g[sx] /= s
        return g, m

    @classmethod
    def from_vector(cls, agent_id: str, space: GoalSpace, g: Sequence[float], mask: Sequence[float], **kw):
        return cls(agent_id=agent_id, goals={space.names[i]: round(float(g[i]), 4)
                                             for i in range(space.dim) if mask[i] > 0}, **kw)
