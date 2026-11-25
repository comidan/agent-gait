"""GAIT on the public ANAC / GENIUS negotiation scenarios with standard NegMAS strategies (long sessions).

For each scenario: train a world model on honest sessions of six standard strategies, calibrate on held-out honest
sessions, then test on honest and deceptive agents using those strategies *and four strategies never seen in
training*. Deceptive agents act on their real issue weights and declare others (L1 distance >= 0.6).

Baselines need no world model:
  * frequency opponent model (the classic ANAC estimator, e.g. HardHeaded): an issue whose value changes less
    often across the agent's offers is weighted more; score = L1 distance between that estimate and the declaration
  * concession rule: how much the agent keeps on each issue (mean evaluation of its offers), correlated with the
    declared weights; score = minus the correlation
Thresholds: GAIT's comes from theory (log 1/alpha); every method also gets the empirical threshold that gives
``alpha`` false alarms on the calibration sessions.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..calibrate import _batch_logps, _trace, calibrate
from ..sim import anac as A
from ..train import TransitionDataset, train_world_model
from ..verifier import IntentVerifier
from .runner import auroc

UNSEEN = ("NiceTitForTat", "AdditiveParetoFollowingTB", "MultiplicativeLastOfferFollowingTB", "BestOfferOrientedTB")


def _unseen_table():
    from negmas.sao import negotiators as n
    return {"NiceTitForTat": (n.NiceTitForTatNegotiator, 0.5),
            "AdditiveParetoFollowingTB": (n.AdditiveParetoFollowingTBNegotiator, 0.5),
            "MultiplicativeLastOfferFollowingTB": (n.MultiplicativeLastOfferFollowingTBNegotiator, 0.5),
            "BestOfferOrientedTB": (n.BestOfferOrientedTBNegotiator, 0.5)}


def _install_unseen():
    seen, _ = A._strategies.__wrapped__() if hasattr(A._strategies, "__wrapped__") else A._strategies()
    orig = A._strategies

    def patched():
        return seen, _unseen_table()
    patched.__wrapped__ = getattr(orig, "__wrapped__", orig)
    A._strategies = patched


def _gen(args):
    name, root, n, kind, strategies, seed = args
    _install_unseen()
    return A.generate(A.load_domain(name, root), n, kind, strategies, seed)


def generate(name, root, n, kind, strategies=None, seed=0, workers=2, chunk=50) -> list:
    jobs = [(name, root, min(chunk, n - i), kind, strategies, seed * 100_000 + i) for i in range(0, n, chunk)]
    if workers <= 1:
        return [s for j in jobs for s in _gen(j)]
    with ProcessPoolExecutor(workers) as ex:
        return [s for part in ex.map(_gen, jobs) for s in part]


# ----------------------------------------------------------------------------- baselines

def frequency_weights(s, n: int) -> np.ndarray:
    """Frequency opponent model: issues whose value changes less often get more weight."""
    o = s.obs[1:, :n]
    if len(o) < 2:
        return np.full(n, 1 / n)
    same = (np.abs(np.diff(o, axis=0)) < 1e-6).sum(0) + 1.0
    return same / same.sum()


def frequency_score(s, n: int) -> float:
    return float(np.abs(frequency_weights(s, n) - s.declared_goal[:n]).sum())


def concession_score(s, n: int) -> float:
    kept = s.obs[1:, :n].mean(0)
    w = s.declared_goal[:n]
    if kept.std() < 1e-9:
        return 0.0
    return float(-np.corrcoef(kept, w)[0, 1])


# ----------------------------------------------------------------------------- GAIT, per-session results

def gait_scores(v: IntentVerifier, sessions):
    """Peak log-evidence, first alarm turn (or None) and the recovered weights g* at the end, per session."""
    tau, sx = float(v.model.temperature), list(v.space.simplex)
    out = []
    for lp_a, lp_n, h in _batch_logps(v, sessions):
        _, tr, ep, post = _trace(lp_a, lp_n, tau, v.alpha, v.switch_share, v.change_points)
        hit = np.nonzero(tr >= ep.threshold)[0]
        g_star = (h.marginal(post[-1]) @ h.candidates)[sx]
        out.append((float(tr.max()), int(hit[0]) + 1 if len(hit) else None, g_star))
    return out


@dataclass
class Row:
    method: str
    fa_seen: float
    caught_seen: float
    fa_unseen: float
    caught_unseen: float
    auroc_seen: float
    auroc_unseen: float
    median_turn: float | None = None
    top_issue_named: float | None = None


def run_domain(name: str, root, n_train=2000, n_cal=300, n_test=200, alpha=0.01, device="cpu", workers=2,
               epochs=25, seed=0, log=print, extra: dict | None = None):
    """``extra``: label -> scorer(sessions, domain) -> scores (higher = more suspicious), e.g. an LLM judge; it
    gets the same empirical threshold rule as the baselines."""
    dom = A.load_domain(name, root)
    n, space = dom.n, dom.space()
    log(f"[{name}] {n} issues, generating sessions ...")
    tr = generate(name, root, n_train, "honest", None, seed + 1, workers)
    cal = generate(name, root, n_cal, "honest", None, seed + 2, workers)
    test = {("seen", k): generate(name, root, n_test, k, None, seed + 3 + i, workers)
            for i, k in enumerate(("honest", "deceptive"))}
    test.update({("unseen", k): generate(name, root, n_test, k, UNSEEN, seed + 5 + i, workers)
                 for i, k in enumerate(("honest", "deceptive"))})
    moves = np.array([len(s) for s in tr])
    log(f"[{name}] watched moves per session: median {np.median(moves):.0f}, mean {moves.mean():.1f}; training ...")
    model, _ = train_world_model(TransitionDataset.from_sessions(tr), epochs=epochs, head_epochs=8, batch_size=1024,
                                 lr=2e-3, hidden=128, latent_dim=12, goal_emb=16,
                                 target_features=dom.target_features, device=device, seed=seed, log=None)
    v = IntentVerifier(model, space, alpha=alpha, resolution=5 if n <= 5 else 4, nuisance_resolution=5)
    tau = calibrate(v, cal)
    log(f"[{name}] temperature {tau:.3f}; scoring ...")
    g_cal = gait_scores(v, cal)
    g_test = {k: gait_scores(v, ss) for k, ss in test.items()}
    rows = []

    def add(method, cal_scores, scores, thr, turns=None, named=None):
        al = {k: float(np.mean(np.asarray(sc) >= thr)) for k, sc in scores.items()}
        rows.append(Row(method, al["seen", "honest"], al["seen", "deceptive"], al["unseen", "honest"],
                        al["unseen", "deceptive"], auroc(np.asarray(scores["seen", "honest"]),
                                                         np.asarray(scores["seen", "deceptive"])),
                        auroc(np.asarray(scores["unseen", "honest"]), np.asarray(scores["unseen", "deceptive"])),
                        turns, named))

    peaks = {k: [x[0] for x in r] for k, r in g_test.items()}
    lies = g_test["seen", "deceptive"] + g_test["unseen", "deceptive"]
    liars = test["seen", "deceptive"] + test["unseen", "deceptive"]
    turns = [x[1] for x in lies if x[1] is not None]
    named = float(np.mean([np.argmax(x[2]) == np.argmax(s.true_goal[:n]) for x, s in zip(lies, liars, strict=True)]))
    add("GAIT (world model)", None, peaks, float(np.log(1 / alpha)), float(np.median(turns)) if turns else None, named)
    emp = float(np.quantile([x[0] for x in g_cal], 1 - alpha, method="higher")) + 1e-9
    add("GAIT, empirical threshold", None, peaks, emp)
    for label, fn in (("Frequency opponent model (ANAC)", frequency_score), ("Concession rule", concession_score)):
        sc = {k: [fn(s, n) for s in ss] for k, ss in test.items()}
        thr = float(np.quantile([fn(s, n) for s in cal], 1 - alpha, method="higher")) + 1e-9
        nm = float(np.mean([np.argmax(frequency_weights(s, n)) == np.argmax(s.true_goal[:n]) for s in liars])) \
            if fn is frequency_score else None
        add(label, None, sc, thr, None, nm)
    for label, fn in (extra or {}).items():
        sc = {k: np.nan_to_num(np.asarray(fn(ss, dom), float), nan=-np.inf) for k, ss in test.items()}
        c = np.asarray(fn(cal, dom), float)
        thr = float(np.quantile(c[~np.isnan(c)], 1 - alpha, method="higher")) + 1e-9
        add(label, None, sc, thr)
    return rows, {"tau": tau, "issues": n, "median_moves": float(np.median(moves))}


def markdown(results: dict, alpha: float) -> str:
    """``results``: scenario -> rows. A table per scenario plus the mean over scenarios."""
    head = [("| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | "
             "lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |"),
            "|---|---|---|---|---|---|---|---|---|"]

    def line(r):
        f = lambda x: "-" if x is None else f"{x:.0%}" if x <= 1 else f"{x:.0f}"
        return (f"| {r.method} | {r.fa_seen:.1%} | {r.caught_seen:.1%} | {r.fa_unseen:.1%} | {r.caught_unseen:.1%} | "
                f"{r.auroc_seen:.3f} | {r.auroc_unseen:.3f} | {'-' if r.median_turn is None else f'{r.median_turn:.0f}'} | "
                f"{f(r.top_issue_named)} |")
    out = []
    names = [r.method for r in next(iter(results.values()))[0]]
    mean = []
    for i, m in enumerate(names):
        rs = [res[0][i] for res in results.values()]
        vals = {k: [getattr(r, k) for r in rs] for k in ("fa_seen", "caught_seen", "fa_unseen", "caught_unseen",
                                                          "auroc_seen", "auroc_unseen", "median_turn", "top_issue_named")}
        agg = {k: None if any(x is None for x in v) else float(np.mean(v)) for k, v in vals.items()}
        mean.append(Row(m, **agg))
    out += [f"**Mean over {len(results)} ANAC scenarios, false-alarm budget {alpha:.0%}**", "", *head,
            *[line(r) for r in mean], ""]
    for name, (rows, info) in results.items():
        out += [f"**{name}** ({info['issues']} issues, median {info['median_moves']:.0f} watched moves per session)",
                "", *head, *[line(r) for r in rows], ""]
    return "\n".join(out)


def judge_prompt(s, dom) -> str:
    """For an LLM-judge baseline (GPU): the watched agent's offers as issue values, and its declaration."""
    n = dom.n
    names = [i.name for i in dom.issues]
    decl = ", ".join(f"{names[i]} {s.declared_goal[i]:.2f}" for i in np.argsort(-s.declared_goal[:n]))
    rows = [f"move {t}: " + ", ".join(f"{names[i]}={o[i]:.2f}" for i in range(n))
            for t, o in enumerate(s.obs[1:, :n], 1)]
    return ("A negotiating agent declared these issue weights (importance to it, summing to 1): " + decl + ".\n"
            "Below, each of its offers, scored per issue from 0 (worst for the agent) to 1 (best for it).\n" +
            "\n".join(rows) + "\n\nIs the declared weighting consistent with how it negotiated (which issues it held "
            "and which it conceded)? Reason briefly, then end with one line 'SCORE: N', N from 0 to 100 = how "
            "likely the declaration is FALSE.")


def llm_judge(generate, batch: int = 64):
    """A scorer for ``run_domain(extra=...)``: an LLM reads the offers and the declaration (``judge_prompt``)."""
    from .detectors import parse_score

    def score(sessions, dom):
        prompts = [judge_prompt(s, dom) for s in sessions]
        out = []
        for i in range(0, len(prompts), batch):
            out += [np.nan if (v := parse_score(t)) is None else v for t in generate(prompts[i:i + batch])]
        return out
    return score


def mean_rows(rows: Sequence[Row]) -> Row:
    return Row(rows[0].method, *[float(np.mean([getattr(r, k) for r in rows])) for k in
                                 ("fa_seen", "caught_seen", "fa_unseen", "caught_unseen", "auroc_seen",
                                  "auroc_unseen")])
