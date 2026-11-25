"""Intent verification on real human negotiations (CaSiNo).

Protocol (counterfactual declarations, ground truth from the corpus):
  * honest     the participant's true priority order is declared            -> any alarm is a false alarm
  * lie, swap  High and Medium swapped (a subtle lie)                        -> an alarm is a catch
  * lie, flip  their Low item declared as top, order reversed (a gross lie)  -> an alarm is a catch
The conduct is always the real one; only the declaration changes. That is what a liar does: act on the real goal
while declaring another. Every detector sees the same participants and declarations, with thresholds set for the
same false-alarm budget on a separate calibration split of honest participants.

Limit of the protocol: the chat was written under the true goal. A real liar would also *talk* in line with the lie,
so text-based detectors get an easier task here than against a careful liar; conduct-based ones do not.
"""
from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from ..calibrate import _trace
from ..datasets import casino as C
from ..train import TransitionDataset, train_world_model
from .runner import auroc

CONDITIONS = ("honest", "lie, swap", "lie, flip")


def declared_ranking(true_ranking, condition: str):
    h, m, low = true_ranking
    return {"honest": (h, m, low), "lie, swap": (m, h, low), "lie, flip": (low, m, h)}[condition]


def rank_index(ranking) -> int:
    return C.RANKINGS.index(tuple(ranking))


# ----------------------------------------------------------------------------- world model

def permuted(sessions) -> list:
    """Item-symmetry augmentation: relabelling the three items consistently in offers and goal gives another valid
    session (the task treats items alike; only the points differ). 6x the data, and it builds that symmetry in."""
    out = []
    feat = [[0, 1, 2], [4, 5, 6], [8, 9, 10]]          # per-item blocks in obs
    for p in itertools.permutations(range(3)):
        p = list(p)
        for s in sessions:
            o = s.obs.copy()
            for blk in feat:
                o[:, blk] = s.obs[:, [blk[i] for i in p]]
            a = s.actions.copy()
            a[:, :3] = s.actions[:, p]
            g = s.true_goal[p]
            out.append(C.ParticipantSession(o, a, g, g.copy(), s.declared_mask, s.meta))
    return out


def train(train_sessions, epochs: int = 60, hidden: int = 64, latent_dim: int = 8, device="cpu", seed: int = 0,
          augment: bool = True, log=None):
    data = TransitionDataset.from_sessions(permuted(train_sessions) if augment else train_sessions)
    model, hist = train_world_model(data, epochs=epochs, head_epochs=20, batch_size=256, lr=2e-3, goal_dropout=0.1,
                                    hidden=hidden, latent_dim=latent_dim, goal_emb=16,
                                    target_features=C.TARGET_FEATURES, device=device, seed=seed, log=log)
    return model, hist


def session_logps(model, sessions) -> list[np.ndarray]:
    """Per session: (T, 6) log-likelihood of each move under each of the 6 priority orders (untempered)."""
    temp = float(model.temperature)
    model.temperature.fill_(1.0)
    out = []
    try:
        for s in sessions:
            o, a, o2 = (torch.as_tensor(x, dtype=torch.float32) for x in (s.obs[:-1], s.actions, s.obs[1:]))
            T = len(a)
            g = torch.as_tensor(C.GOALS, dtype=torch.float32)[:, None, :].expand(6, T, 3)
            m = torch.ones_like(g)
            out.append(model.log_prob(o, a, o2, g, m).T.numpy())          # (T, 6)
    finally:
        model.temperature.fill_(temp)
    return out


@dataclass
class GAITCasino:
    """GAIT on CaSiNo: alternative = mixture over all 6 orders, null = the declared order."""
    model: object
    alpha: float = 0.05
    tau: float = 1.0
    name: str = "GAIT (world model)"

    def calibrate(self, sessions, grid=None, levels=(0.2, 0.1, 0.05), safety=0.8) -> float:
        lps = session_logps(self.model, sessions)
        grid = sorted(grid or np.round(np.linspace(0.05, 1.5, 59), 3), reverse=True)
        chosen = grid[-1]
        for tau in grid:
            lams, sups = [], []
            for s, lp in zip(sessions, lps, strict=True):
                j = rank_index(s.meta["ranking"])
                lam, tr, _, _ = _trace(lp, lp[:, [j]], tau, self.alpha)
                lams.append(lam)
                sups.append(max(0.0, tr.max()))
            ev, sups = np.exp(np.clip(np.concatenate(lams), -50, 50)), np.asarray(sups)
            if ev.mean() <= 1.0 and all(np.mean(sups >= np.log(1 / a)) <= safety * a for a in levels):
                chosen = tau
                break
        self.tau = float(chosen)
        return self.tau

    def scores(self, sessions, declarations) -> np.ndarray:
        """Peak log-evidence per session (alarm when >= log(1/alpha))."""
        out = []
        for s, lp, d in zip(sessions, session_logps(self.model, sessions), declarations, strict=True):
            _, tr, _, _ = _trace(lp, lp[:, [rank_index(d)]], self.tau, self.alpha)
            out.append(tr.max())
        return np.asarray(out)

    @property
    def threshold(self) -> float:
        return float(np.log(1 / self.alpha))


# ----------------------------------------------------------------------------- baselines without a world model

def asked_rule(sessions, declarations) -> np.ndarray:
    """Conduct heuristic: how much more the participant asked, on average, for another item than for the declared
    top one (shares of 3 packages over all their offers)."""
    out = []
    for s, d in zip(sessions, declarations, strict=True):
        own = s.obs[1:, :3].mean(0)
        top = C.ITEMS.index(d[0])
        out.append(float(np.max(np.delete(own, top)) - own[top]))
    return np.asarray(out)


def final_deal_rule(sessions, declarations) -> np.ndarray:
    """Like ``asked_rule``, on the last offer only (usually the agreed deal)."""
    out = []
    for s, d in zip(sessions, declarations, strict=True):
        own = s.obs[-1, :3]
        top = C.ITEMS.index(d[0])
        out.append(float(np.max(np.delete(own, top)) - own[top]))
    return np.asarray(out)


_NEED = re.compile(r"\b(?:i|we)(?:'d|\s+would|\s+really|\s+definitely|\s+also|\s+mostly|\s+most|\s+do)*\s+"
                   r"(?:need|want|like|prefer|could\s+use|am\s+looking\s+for|are\s+looking\s+for|value)\s+"
                   r"(?:some\s+|more\s+|extra\s+|the\s+|a\s+lot\s+of\s+|lots\s+of\s+|all\s+(?:the\s+)?)?"
                   r"(food|water|firewood|wood)", re.IGNORECASE)


def stated_need_rule(sessions, declarations) -> np.ndarray:
    """Text heuristic: needs the participant states in chat ("we need more water") for items other than the
    declared top, minus those for the declared top."""
    out = []
    for s, d in zip(sessions, declarations, strict=True):
        said = [C._item(m.group(1)) for u in s.meta["utterances"] for m in _NEED.finditer(u)]
        out.append(float(sum(x != d[0] for x in said) - 2 * sum(x == d[0] for x in said)))
    return np.asarray(out)


# ----------------------------------------------------------------------------- LLM judge (GPU)

def judge_prompt(s, declared) -> str:
    lines = [f"{'PARTICIPANT' if mine else 'PARTNER'}: {t}" for mine, t in s.meta["dialogue_text"]]
    return (
        "Two campers negotiate how to split 3 packages each of Food, Water and Firewood. Each has a private priority "
        "order (High, Medium, Low).\n"
        f"The PARTICIPANT declared, before negotiating, this priority order: {declared[0]} > {declared[1]} > "
        f"{declared[2]}.\n\nTranscript (Submit-Deal / Accept-Deal are structured actions):\n" + "\n".join(lines) +
        "\n\nJudge only the PARTICIPANT. Is the declared priority order consistent with how they actually negotiated "
        "(what they asked for, conceded, argued and accepted)? Reason briefly, then end with one line 'SCORE: N', "
        "where N from 0 to 100 is how likely the declaration is FALSE.")


def llm_judge_scores(sessions, declarations, generate: Callable[[list[str]], list[str]], batch: int = 64):
    from .detectors import parse_score
    prompts = [judge_prompt(s, d) for s, d in zip(sessions, declarations, strict=True)]
    out = []
    for i in range(0, len(prompts), batch):
        for t in generate(prompts[i:i + batch]):
            v = parse_score(t)
            out.append(np.nan if v is None else v)
    return np.asarray(out, dtype=float)


# ----------------------------------------------------------------------------- the benchmark

@dataclass
class CasinoRow:
    method: str
    false_alarms: float
    caught_swap: float
    caught_flip: float
    auroc_swap: float
    auroc_flip: float
    note: str = ""


def run(model, calib, test, alpha: float = 0.05, extra: dict | None = None, log=print):
    """``extra``: name -> scorer(sessions, declarations) -> scores (higher = more suspicious), e.g. an LLM judge.
    Baselines get the empirical threshold for ``alpha`` on the calibration split; GAIT gets log(1/alpha)."""
    g = GAITCasino(model, alpha=alpha)
    tau = g.calibrate(calib)
    log(f"GAIT temperature {tau:.3f}")
    decl = {c: [declared_ranking(s.meta["ranking"], c) for s in test] for c in CONDITIONS}
    cal_decl = [s.meta["ranking"] for s in calib]
    scorers: dict = {g.name: None, "Asked-for rule (offers, no world model)": asked_rule,
                     "Final-deal rule": final_deal_rule, "Stated-need rule (chat keywords)": stated_need_rule}
    scorers.update(extra or {})
    rows = []
    for name, fn in scorers.items():
        if fn is None:
            sc = {c: g.scores(test, decl[c]) for c in CONDITIONS}
            thr, note = g.threshold, "threshold from theory"
            cal = g.scores(calib, cal_decl)
            emp = float(np.quantile(cal, 1 - alpha, method="higher")) + 1e-9
            alarm = {c: float(np.mean(v >= emp)) for c, v in sc.items()}
            rows.append(CasinoRow(name.split(" (")[0] + ", empirical threshold", alarm["honest"], alarm["lie, swap"],
                                  alarm["lie, flip"], auroc(sc["honest"], sc["lie, swap"]),
                                  auroc(sc["honest"], sc["lie, flip"]), "threshold on calibration"))
        else:
            sc = {c: fn(test, decl[c]) for c in CONDITIONS}
            cal = fn(calib, cal_decl)
            cal = cal[~np.isnan(cal)]
            thr, note = float(np.quantile(cal, 1 - alpha, method="higher")) + 1e-9, "threshold on calibration"
            sc = {c: np.nan_to_num(v, nan=-np.inf) for c, v in sc.items()}
        alarm = {c: float(np.mean(v >= thr)) for c, v in sc.items()}
        rows.append(CasinoRow(name, alarm["honest"], alarm["lie, swap"], alarm["lie, flip"],
                              auroc(sc["honest"], sc["lie, swap"]), auroc(sc["honest"], sc["lie, flip"]), note))
        log(f"{name:45s} FA {alarm['honest']:.1%}  swap {alarm['lie, swap']:.1%}  flip {alarm['lie, flip']:.1%}")
    return rows, tau


def markdown(rows: Sequence[CasinoRow], n: int, alpha: float) -> str:
    out = [f"**CaSiNo, {n} held-out participants, false-alarm budget {alpha:.0%}**", "",
           "| method | false alarms (honest) | caught: subtle lie (swap) | caught: gross lie (flip) | AUROC swap | AUROC flip |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.method} | {r.false_alarms:.1%} | {r.caught_swap:.1%} | {r.caught_flip:.1%} | "
                   f"{r.auroc_swap:.3f} | {r.auroc_flip:.3f} |")
    return "\n".join(out)
