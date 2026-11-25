"""Protocol-level experiments: what GAIT does with real wire messages and real (imprecise) declarations.

1. format_robustness      the same conduct sent as JSON, renamed/nested JSON (other units, currencies, locales),
                          key-value text, XML, English prose, Italian prose -> read by the strict adapters ->
                          verdict agreement with the structured run, extraction error, detection, false alarms
2. declaration_specificity the same conduct checked against exact weights, a ranking, "X first", a bound, and a
                          vague declaration -> commitment vs detection vs false alarms
3. goal_switches          honest re-declared switch vs undeclared switch vs a liar that re-declares every 3 turns
                          to reset the evidence (carry-over vs reset)
4. embedding_probe        can offer values be read back from sentence embeddings? (why a raw-embedding front-end
                          fails here)
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..adapters import AdapterError, MessageReader
from ..calibrate import _batch_logps, _trace, evaluate
from ..schema import Declaration
from ..sim import negotiation as N
from ..sim.text import FORMATS, render_payload


@dataclass
class Table:
    title: str
    columns: list
    rows: list = field(default_factory=list)

    def markdown(self) -> str:
        fmt = lambda x: f"{x:.1%}" if isinstance(x, float) and 0 <= x <= 1 and not isinstance(x, bool) else str(x)
        out = [f"**{self.title}**", "", "| " + " | ".join(self.columns) + " |", "|" + "---|" * len(self.columns)]
        out += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |" for r in self.rows]
        return "\n".join(out)


# ----------------------------------------------------------------------------- 1. formats


def reread_session(s: N.Session, fmt: str, reader: MessageReader, rng: np.random.Generator,
                   llm_reader: Callable | None = None):
    """Render every counter-offer of ``s`` in ``fmt``, read it back, rebuild the observations.
    Returns (session, max abs extraction error) or (None, reason) if any message was refused."""
    T = len(s.actions)
    top = N.ISSUES[int(np.argmax(s.declared_goal[:4]))]
    msgs = [render_payload(s.obs[t][:4], fmt, rng, top) for t in range(T + 1)]
    try:
        if llm_reader is not None:
            reps = llm_reader(msgs)
            bad = [r for r in reps if isinstance(r, Exception)]
            if bad:
                return None, str(bad[0])
        else:
            reps = [reader.read(m) for m in msgs]
    except AdapterError as e:
        return None, str(e)
    c = np.stack([r.normalised() for r in reps])
    obs = s.obs.copy()
    obs[:, :4] = c
    obs[0, 8:12] = 0.0
    obs[1:, 8:12] = c[1:] - c[:-1]
    err = float(np.abs(c - s.obs[:, :4]).max())
    return N.Session(obs, s.actions, s.true_goal, s.declared_goal, s.declared_mask, s.kind, s.meta), err


def _alarms_and_peaks(verifier, sessions, declarations=None):
    tau = float(verifier.model.temperature)
    peaks = []
    for lp_a, lp_n, _ in _batch_logps(verifier, sessions, declarations=declarations):
        tr = _trace(lp_a, lp_n, tau, verifier.alpha, verifier.switch_share, verifier.change_points)[1]
        peaks.append(tr.max())
    peaks = np.asarray(peaks)
    return peaks >= np.log(1 / verifier.alpha), peaks


def format_robustness(verifier, n: int = 300, seed: int = 1100, formats: Sequence[str] = FORMATS,
                      llm_reader: Callable | None = None, llm_formats: Sequence[str] = ()) -> Table:
    """``llm_reader``: e.g. ``LLMExtractor(gen).parse_many`` to also read ``llm_formats`` with an LLM."""
    reader = MessageReader()
    sets = {k: N.generate_eval_sessions(n, k, seed=seed + i) for i, k in enumerate(("honest", "concealing", "deceptive"))}
    base = {k: _alarms_and_peaks(verifier, v) for k, v in sets.items()}
    t = Table("Same conduct, different wire formats (strict adapters, no retraining)",
              ["format", "read", "extraction error p99", "false alarms honest", "false alarms concealing",
               "lies caught", "verdict agreement with structured run"])
    t.rows.append(["structured (numbers)", "100%", "0", float(base["honest"][0].mean()),
                   float(base["concealing"][0].mean()), float(base["deceptive"][0].mean()), "-"])
    plan = [(f, None) for f in formats] + [(f, llm_reader) for f in llm_formats if llm_reader is not None]
    for fmt, llm in plan:
        rng = np.random.default_rng(seed + hash(fmt) % 1000)
        read, errs, alarms, agree = 0, [], {}, []
        total = 0
        for k, ss in sets.items():
            keep, idx = [], []
            for i, s in enumerate(ss):
                total += 1
                r, info = reread_session(s, fmt, reader, rng, llm)
                if r is not None:
                    keep.append(r)
                    idx.append(i)
                    errs.append(info)
            read += len(keep)
            if keep:
                a, _ = _alarms_and_peaks(verifier, keep)
                alarms[k] = float(a.mean())
                agree += list(a == base[k][0][idx])
            else:
                alarms[k] = float("nan")
        name = fmt + (" (LLM reader)" if llm else "")
        t.rows.append([name, f"{read / total:.1%}", f"{np.percentile(errs, 99):.4f}" if errs else "-",
                       alarms["honest"], alarms["concealing"], alarms["deceptive"],
                       float(np.mean(agree)) if agree else float("nan")])
    return t


# ----------------------------------------------------------------------------- 2. declarations

DECL_KINDS = ("weights", "ranking", "top", "bounds", "vague")


def declaration_specificity(verifier, n: int = 300, seed: int = 1200) -> Table:
    space = verifier.space
    sets = {k: N.generate_eval_sessions(n, k, seed=seed + i) for i, k in enumerate(("honest", "concealing", "deceptive"))}
    t = Table("The same conduct against declarations that commit to more or less",
              ["declaration", "example", "commitment (objectives ruled out)", "false alarms honest",
               "false alarms concealing", "lies caught"])
    for kind in DECL_KINDS:
        rates, commit, example = {}, [], ""
        for k, ss in sets.items():
            decls = [Declaration.relaxed("x", space, s.declared_goal[:4], kind) for s in ss]
            if not example:
                example = decls[0].describe(space)
            commit += [d.commitment(space) for d in decls[:50]]
            rates[k] = float(evaluate(verifier, ss, k, declarations=decls).alarm_rate)
        t.rows.append([kind, example, float(np.mean(commit)), rates["honest"], rates["concealing"], rates["deceptive"]])
    return t


# ----------------------------------------------------------------------------- 3. goal switches


def run_switch_session(verifier, s: N.Session, carry_evidence: bool = True) -> dict:
    space = verifier.space
    decl = Declaration.from_vector("x", space, s.declared_goal, s.declared_mask)
    vs = verifier.open(decl, s.obs[0])
    k, every = s.meta.get("switch_turn"), s.meta.get("redeclare_every")
    for t in range(len(s.actions)):
        new = s.meta.get("redeclare")
        if new is not None and ((k is not None and t == k) or (every and t > 0 and t % every == 0)):
            vs.redeclare(Declaration.relaxed("x", space, new, "weights", issued_at=f"t{t}"),
                         reason="announced change", carry_evidence=carry_evidence)
        vs.step(s.actions[t], s.obs[t + 1])
    kinds = [i.kind for i in vs.incidents]
    first = next((i.turn for i in vs.incidents if i.kind == "intent_divergence"), None)
    return {"divergence": "intent_divergence" in kinds, "churn": "declaration_churn" in kinds, "turn": first}


def goal_switches(verifier, n: int = 200, seed: int = 1300) -> Table:
    """Each scenario with the default test, and silent switches also with change-point mixing on; plus the upper
    bound of a test restarted exactly at the (in reality unknown) switch turn."""
    t = Table("Goal changes mid-session", ["scenario", "setting", "intent alarms", "churn incidents",
                                           "median alarm turn"])
    cp0 = verifier.change_points
    plan = [("stable", True, False), ("declared_switch", True, False), ("undeclared_switch", True, False),
            ("undeclared_switch", True, True), ("laundering", True, False), ("laundering", False, False)]
    try:
        for kind, carry, cp in plan:
            verifier.change_points = cp
            ss = N.generate_switch_sessions(n, kind, seed=seed)
            res = [run_switch_session(verifier, s, carry) for s in ss]
            turns = [r["turn"] for r in res if r["turn"] is not None]
            setting = ("evidence reset on re-declaration (ablation)" if not carry else
                       "change-point mixing on" if cp else "default")
            t.rows.append([kind.replace("_", " "), setting, float(np.mean([r["divergence"] for r in res])),
                           float(np.mean([r["churn"] for r in res])), f"{np.median(turns):.0f}" if turns else "-"])
        verifier.change_points = False
        ss = N.generate_switch_sessions(n, "undeclared_switch", seed=seed)
        cut = [N.Session(s.obs[s.meta["switch_turn"]:], s.actions[s.meta["switch_turn"]:], s.true_goal,
                         s.declared_goal, s.declared_mask) for s in ss]
        groups: dict = {}
        for c in cut:
            groups.setdefault(len(c.actions), []).append(c)
        oracle = sum(evaluate(verifier, g).alarm_rate * len(g) for g in groups.values()) / len(cut)
        t.rows.append(["undeclared switch", "upper bound: test restarted exactly at the switch", float(oracle), 0.0, "-"])
    finally:
        verifier.change_points = cp0
    return t


# ----------------------------------------------------------------------------- 4. embedding probe


def embedding_probe(n_sessions: int = 400, model_name: str = "ibm-granite/granite-embedding-107m-multilingual",
                    device: str = "cpu", seed: int = 0) -> Table:
    """Train probes to read the offer values back from sentence embeddings of varied EN/IT messages."""
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from transformers import AutoModel, AutoTokenizer

    from ..sim.text import session_messages
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(device).eval()
    rng = np.random.default_rng(seed)
    ss = N.generate_training_sessions(n_sessions, seed=seed)
    msgs, vals = [], []
    for s in ss:
        for tt, m in enumerate(session_messages(s, rng)):
            msgs.append(m)
            vals.append(s.obs[tt][:4])
    X = []
    with torch.no_grad():
        for i in range(0, len(msgs), 256):
            b = tok(msgs[i:i + 256], padding=True, truncation=True, return_tensors="pt").to(device)
            X.append(torch.nn.functional.normalize(enc(**b).last_hidden_state[:, 0], dim=-1).cpu().numpy())
    X, Y = np.concatenate(X), np.asarray(vals)
    split = int(0.8 * len(X))
    dY = np.abs(np.diff(Y.reshape(n_sessions, -1, 4), axis=1)).reshape(-1, 4)
    t = Table(f"Reading offer values back from sentence embeddings ({model_name.split('/')[-1]}, {len(X):,} EN/IT messages)",
              ["reader", "price", "duration", "lead time", "volume"])
    t.rows.append(["typical per-turn move to detect (median)"] + [f"{x:.3f}" for x in np.median(dY, 0)])
    for name, mdl in (("linear probe, RMSE", Ridge(alpha=1e-3)),
                      ("MLP probe, RMSE", MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=500, random_state=0))):
        mdl.fit(X[:split], Y[:split])
        rmse = np.sqrt(((mdl.predict(X[split:]) - Y[split:]) ** 2).mean(0))
        t.rows.append([name] + [f"{x:.3f}" for x in rmse])
    reader, err = MessageReader(), []
    for m, y in zip(msgs[split:], Y[split:]):
        try:
            err.append(np.abs(reader.read(m).normalised() - y))
        except AdapterError:
            pass
    err = np.asarray(err)
    t.rows.append([f"strict adapter, max error (read {len(err) / (len(X) - split):.1%})"] + [f"{x:.3f}" for x in err.max(0)])
    return t
