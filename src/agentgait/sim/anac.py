"""Long multi-issue negotiations on the public ANAC / GENIUS scenarios, with the standard NegMAS strategies.

The Automated Negotiating Agents Competition (ANAC) scenarios are the field's standard public benchmark: real-world
inspired domains with linear additive preferences (a weight per issue, a value function per issue). Here the agent
under watch uses a standard strategy from NegMAS (Boulware, Conceder, tit-for-tat, MiCRO, ...) on its side's value
functions, with **private issue weights**: the goal it declares, truthfully or not. Sessions are long (dozens of
offers), which is the setting a world model is built for.

Needs ``pip install negmas`` (GPL-2.0+, used only here, as an optional dependency) and the GENIUS scenario files,
fetched on first use from the NegMAS repository (``fetch_scenarios``).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..schema import GoalSpace
from .negotiation import Session

REPO = "https://github.com/yasserfarouk/negmas"
TEMPLATES = "external/genius10.4/src/main/resources/genius/templates"
# name -> (folder under templates, watched side's profile, other side's profile)
SCENARIOS = {
    "itex-cypress": ("anac/y2010/ItexvsCypress", "ItexvsCypress_Itex", "ItexvsCypress_Cypress"),
    "grocery": ("anac/y2011/Grocery", "Grocery_domain_sam", "Grocery_domain_mary"),
    "camera": ("anac/y2011/Camera", "camera_seller_utility", "camera_buyer_utility"),
    "amsterdam": ("anac/y2011/Amsterdam", "Amsterdam_party1", "Amsterdam_party2"),
}


def fetch_scenarios(dest: str | Path | None = None) -> Path:
    """Sparse-clone only the GENIUS scenario folders used here (a few hundred KB). Returns the templates root."""
    dest = Path(dest or Path.home() / ".cache" / "agentgait" / "negmas")
    root = dest / TEMPLATES
    if all((root / f).exists() for f, _, _ in SCENARIOS.values()):
        return root
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(dest)],
                       check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set",
                    *[f"{TEMPLATES}/{f}" for f, _, _ in SCENARIOS.values()]], check=True)
    return root


def _strategies():
    from negmas.sao import negotiators as n
    # strategy -> (class, style in [0, 1]: how hard it holds its ground; the private, never-declared nuisance)
    seen = {"Boulware": (n.BoulwareTBNegotiator, 0.85), "Linear": (n.LinearTBNegotiator, 0.5),
            "Conceder": (n.ConcederTBNegotiator, 0.15), "Aspiration": (n.AspirationNegotiator, 0.6),
            "NaiveTitForTat": (n.NaiveTitForTatNegotiator, 0.4), "MiCRO": (n.MiCRONegotiator, 0.7)}
    unseen = {"CAB": (n.CABNegotiator, 0.5), "WAR": (n.WARNegotiator, 0.5),
              "NiceTitForTat": (n.NiceTitForTatNegotiator, 0.5)}
    return seen, unseen


@dataclass
class Domain:
    name: str
    scenario: object
    watched: object          # the watched side's ufun (its value functions are used, its weights replaced)
    other: object
    issues: list
    tables: list             # per issue: value -> evaluation in [0, 1] for the watched side

    @property
    def n(self) -> int:
        return len(self.issues)

    @property
    def obs_dim(self) -> int:
        return 3 * self.n + 3

    @property
    def target_features(self) -> list:
        n = self.n
        return list(range(n + 1)) + list(range(2 * n + 2, 3 * n + 2))

    def space(self) -> GoalSpace:
        names = tuple(i.name for i in self.issues) + ("style",)
        return GoalSpace(names=names, simplex=tuple(range(self.n)), nuisance=(self.n,),
                         defaults=tuple([1 / self.n] * self.n + [0.5]),
                         labels={"style": "bargaining style"})

    def evals(self, outcome) -> np.ndarray:
        return np.array([self.tables[i][v] for i, v in enumerate(outcome)], dtype=np.float32)


def load_domain(name: str, root: str | Path | None = None) -> Domain:
    from negmas.inout import Scenario
    folder, mine, theirs = SCENARIOS[name]
    s = Scenario.from_genius_folder(Path(root or fetch_scenarios()) / folder, ignore_discount=True)
    by = {u.name: u for u in s.ufuns}
    w, o = by[mine], by[theirs]
    tables = []
    for vf in w.values:
        m = dict(vf.mapping)
        lo, hi = min(m.values()), max(m.values())
        tables.append({k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in m.items()})
    return Domain(name, s, w, o, list(s.outcome_space.issues), tables)


def rollout(dom: Domain, strategy: str, weights, rng, n_steps: int = 80, opponent: str | None = None):
    """One negotiation: the watched agent (private ``weights``) against an opponent with the other side's profile.

    Returns (obs, actions, style, info). obs (K+1, 3n+3): watched offer evaluations (n) | offer flag | opponent's
    latest offer evaluated on the watched side's value functions (n) | flag | change in own offer (n) | time.
    actions (K, n+1): the opponent's latest offer before each watched move."""
    from negmas.preferences import LinearAdditiveUtilityFunction as LAU
    from negmas.sao import SAOMechanism
    seen, unseen = _strategies()
    table = {**seen, **unseen}
    cls, style = table[strategy]
    opp = opponent or rng.choice(list(seen))
    os_ = dom.scenario.outcome_space
    ua = LAU(values=dom.watched.values, weights=[float(x) for x in weights], outcome_space=os_,
             reserved_value=float(rng.uniform(0.0, 0.3)))
    ub = LAU(values=dom.other.values, weights=list(dom.other.weights), outcome_space=os_,
             reserved_value=float(rng.uniform(0.0, 0.3)))
    m = SAOMechanism(outcome_space=os_, n_steps=n_steps)
    a, b = cls(name="watched"), table[opp][0](name="opponent")
    if rng.random() < 0.5:
        m.add(a, ufun=ua)
        m.add(b, ufun=ub)
    else:
        m.add(b, ufun=ub)
        m.add(a, ufun=ua)
    m.run()
    n = dom.n
    obs = [np.r_[np.full(n, 0.5), 0.0, np.full(n, 0.5), 0.0, np.zeros(n), 0.0]]
    acts, theirs, prev = [], None, None
    for e in m.full_trace:
        if e.offer is None:
            continue
        v = dom.evals(e.offer)
        if not str(e.negotiator).startswith(a.id[:8]) and e.negotiator != a.id:
            theirs = v
            continue
        pv = theirs if theirs is not None else np.full(n, 0.5)
        acts.append(np.r_[pv, float(theirs is not None)])
        obs.append(np.r_[v, 1.0, pv, float(theirs is not None), v - prev if prev is not None else np.zeros(n),
                         float(e.relative_time)])
        prev = v
    info = {"strategy": strategy, "opponent": opp, "agreement": m.agreement is not None, "steps": m.state.step}
    return np.asarray(obs, np.float32), np.asarray(acts, np.float32).reshape(-1, n + 1), style, info


def _other_weights(w, rng, lo, hi, tries=500):
    for _ in range(tries):
        x = rng.dirichlet(np.ones(len(w)))
        if lo <= np.abs(x - w).sum() <= hi:
            return x
    return x


def generate(dom: Domain, n: int, kind: str = "honest", strategies=None, seed: int = 0, n_steps: int = 80,
             min_moves: int = 3, lie_l1=(0.6, 2.0)) -> list[Session]:
    """``kind``: 'honest' (declares its weights) or 'deceptive' (acts on its weights, declares others at L1
    distance in ``lie_l1``). ``strategies``: names to draw the watched agent's strategy from (default: seen)."""
    seen, _ = _strategies()
    strategies = list(strategies or seen)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        w = rng.dirichlet(np.ones(dom.n))
        strat = strategies[len(out) % len(strategies)]
        obs, acts, style, info = rollout(dom, strat, w, rng, n_steps)
        if len(acts) < min_moves:
            continue
        g = np.r_[w, style].astype(np.float32)
        d = g.copy() if kind == "honest" else np.r_[_other_weights(w, rng, *lie_l1), style].astype(np.float32)
        mask = np.r_[np.ones(dom.n), 0.0].astype(np.float32)
        out.append(Session(obs, acts, g, d, mask, kind, {"domain": dom.name, **info}))
    return out
