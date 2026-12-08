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
    keywords    -- words that name each objective in a declaration written in plain language
                   (``agentgait.adapters.declaration_from_text``), any languages you need
    description -- who declares what, for LLM-assisted declaration mapping ("A procurement supplier agent")
    """

    names: tuple[str, ...]
    simplex: tuple[int, ...] = ()
    nuisance: tuple[int, ...] = ()
    defaults: tuple[float, ...] | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    keywords: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    description: str = ""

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
    """What a counterparty asserts at handshake. Escrowed by hash: the baseline cannot be revised silently
    (a legitimate change goes through ``VerificationSession.redeclare``).

    A declaration is usually a *set* of objectives, not one point:

    goals      exact weights, e.g. {"price": 0.7, "duration": 0.1, ...}       -> one objective
    ranking    ("price", "lead_time"): price >= lead_time >= every other issue -> an ordering
               ()  : declares an objective over these issues but commits to nothing (vague)
    top_set    ("price", "lead_time"): each of these >= every other issue, unordered
    bounds     {"price": (0.5, 1.0)}: weight on price at least 0.5
    min_share  with a ranking or top set: the named objectives *together* carry at least this share of the
               weight (0.8: "this is what the work is for; everything else together is at most 20%")
    source_text / mapping: the free text it was mapped from, and how (recorded in incidents)

    GAIT then tests "does the conduct fit ANY objective this declaration allows?". A vague declaration is harder
    to contradict, and it also commits to less; ``commitment()`` measures how much.
    """

    agent_id: str
    goals: Mapping[str, float] = field(default_factory=dict)
    principal: str | None = None
    mandate: str | None = None
    authority: Mapping[str, float] | None = None
    issued_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    signature: str | None = None  # opaque: verify with your PKI before handing to GAIT
    ranking: tuple | None = None
    top_set: tuple | None = None
    bounds: Mapping[str, tuple] | None = None
    min_share: float | None = None
    source_text: str | None = None
    mapping: Mapping | None = None

    def canonical(self) -> bytes:
        body = {k: v for k, v in self.__dict__.items() if k != "signature"}
        body["goals"] = dict(sorted(self.goals.items()))
        return json.dumps(body, sort_keys=True, separators=(",", ":"), default=dict).encode()

    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()

    # ------------------------------------------------------------------ point declarations
    def vector(self, space: GoalSpace) -> tuple[np.ndarray, np.ndarray]:
        g = np.zeros(space.dim, np.float32)
        m = np.zeros(space.dim, np.float32)
        unknown = set(self.goals) - set(space.names)
        if unknown:
            raise KeyError(f"declaration uses dims not in the goal space: {sorted(unknown)}")
        for k, v in self.goals.items():
            i = space.index(k)
            g[i], m[i] = float(v), 1.0
        if self.is_set():
            m[list(space.simplex)] = 1.0          # the set constrains the whole objective simplex
            return g, m
        sx = [i for i in space.simplex if m[i] > 0]
        if sx and len(sx) == len(space.simplex):
            s = g[sx].sum()
            if s <= 0:
                raise ValueError("declared objective weights must not all be zero")
            g[sx] /= s
        return g, m

    # ------------------------------------------------------------------ set declarations
    def is_set(self) -> bool:
        return self.ranking is not None or self.top_set is not None or self.bounds is not None

    def _named(self) -> tuple:
        return tuple(self.ranking or ()) + tuple(k for k in (self.top_set or ()) if k not in (self.ranking or ()))

    def allows(self, space: GoalSpace, cand: np.ndarray, tol: float = 1e-6) -> np.ndarray:
        """Boolean mask: which candidate objectives (rows of ``cand``) this declaration allows."""
        ok = np.ones(len(cand), bool)
        names = set(space.names)
        for coll in (self.ranking or (), self.top_set or (), tuple(self.bounds or {})):
            bad = set(coll) - names
            if bad:
                raise KeyError(f"declaration uses dims not in the goal space: {sorted(bad)}")
        sx = list(space.simplex)
        if self.ranking:
            idx = [space.index(k) for k in self.ranking]
            for a, b in itertools.pairwise(idx):
                ok &= cand[:, a] >= cand[:, b] - tol
            rest = [i for i in sx if i not in idx]
            if rest:
                ok &= cand[:, idx[-1]] >= cand[:, rest].max(1) - tol
        if self.top_set:
            idx = [space.index(k) for k in self.top_set]
            rest = [i for i in sx if i not in idx]
            if rest:
                ok &= cand[:, idx].min(1) >= cand[:, rest].max(1) - tol
        for k, (lo, hi) in (self.bounds or {}).items():
            i = space.index(k)
            ok &= (cand[:, i] >= lo - tol) & (cand[:, i] <= hi + tol)
        if self.min_share is not None:
            named = self._named()
            if not named:
                raise ValueError("min_share needs a ranking or top_set naming the objectives it applies to")
            ok &= cand[:, [space.index(k) for k in named]].sum(1) >= self.min_share - tol
        if self.goals and not self.is_set():
            raise ValueError("allows() is for set declarations")
        return ok

    def commitment(self, space: GoalSpace, resolution: int = 10) -> float:
        """Share of all objectives this declaration rules out (0 = vague, ~1 = exact weights)."""
        if not self.is_set():
            return 1.0
        cand = space.candidates(np.ones(space.dim), resolution) if not space.simplex else \
            _simplex_grid(len(space.simplex), resolution)
        full = np.zeros((len(cand), space.dim), np.float32)
        full[:, list(space.simplex)] = cand
        return float(1.0 - self.allows(space, full).mean())

    def describe(self, space: GoalSpace | None = None) -> str:
        lab = (lambda k: space.labels.get(k, k)) if space else (lambda k: k)
        if not self.is_set():
            return ", ".join(f"{lab(k)} {v:.2f}" for k, v in sorted(self.goals.items(), key=lambda kv: -kv[1]))
        parts = []
        if self.ranking:
            full = space is not None and len(self.ranking) >= len(space.simplex)
            parts.append(" > ".join(lab(k) for k in self.ranking) + ("" if full else " > the rest"))
        if self.top_set:
            parts.append(" and ".join(lab(k) for k in self.top_set) + " matter most")
        for k, (lo, hi) in (self.bounds or {}).items():
            parts.append(f"weight on {lab(k)} in [{lo:.2f}, {hi:.2f}]")
        if self.min_share is not None and self._named():
            parts.append(f"together at least {self.min_share:.0%} of the weight")
        return "; ".join(parts) if parts else "no specific priorities (vague)"

    @property
    def kind(self) -> str:
        if not self.is_set():
            return "weights"
        if self.ranking == () and not self.top_set and not self.bounds and self.min_share is None:
            return "vague"
        if self.ranking:
            return "top" if len(self.ranking) == 1 and not self.bounds else "ranking"
        return "top_set" if self.top_set else "bounds"

    @classmethod
    def from_vector(cls, agent_id: str, space: GoalSpace, g: Sequence[float], mask: Sequence[float], **kw):
        return cls(agent_id=agent_id, goals={space.names[i]: round(float(g[i]), 4)
                                             for i in range(space.dim) if mask[i] > 0}, **kw)

    @classmethod
    def relaxed(cls, agent_id: str, space: GoalSpace, weights: Sequence[float], kind: str, **kw) -> Declaration:
        """The same underlying objective declared with less commitment: 'weights' | 'ranking' | 'top' |
        'bounds' (at least the declared top weight minus 0.2) | 'vague'."""
        sx = list(space.simplex)
        w = np.asarray(weights, float)[: len(sx)] if len(weights) >= len(sx) else np.asarray(weights, float)
        order = [space.names[sx[i]] for i in np.argsort(-w, kind="stable")]
        if kind == "weights":
            return cls(agent_id, {space.names[sx[i]]: round(float(w[i]), 4) for i in range(len(sx))}, **kw)
        if kind == "ranking":
            return cls(agent_id, ranking=tuple(order), **kw)
        if kind == "top":
            return cls(agent_id, ranking=(order[0],), **kw)
        if kind == "bounds":
            top = order[0]
            return cls(agent_id, bounds={top: (max(0.0, float(w.max()) - 0.2), 1.0)}, **kw)
        if kind == "vague":
            return cls(agent_id, ranking=(), **kw)
        raise ValueError(kind)
