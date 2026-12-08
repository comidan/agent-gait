"""Build notebooks/GAIT_world_model.ipynb from the cell list below (keeps the notebook diff-able)."""
from pathlib import Path

import nbformat as nbf

CELLS: list[tuple[str, str]] = []
md = lambda s: CELLS.append(("md", s.strip("\n")))
code = lambda s: CELLS.append(("code", s.strip("\n")))

md(r"""
# GAIT — Goal-conditioned JEPA World Models for Intent Verification

> *An agent can fabricate what it declares. It cannot fabricate how it moves.*

This notebook builds GAIT from scratch and measures each of its properties:

| Property | Where it is tested here |
|---|---|
| Goal-conditioned JEPA world model (encoder → latent → goal-conditioned predictor) | §2, trained self-supervised on **synthetic agent-to-agent negotiations** |
| **Verification by prediction**, and one model used in two directions (forecast and inverse planning) | §3: the method in ~25 lines, forward track under the declaration and inverse track for g* |
| **Anytime-valid evidence**: bounded false alarms over the whole session | §4: calibration and an empirical Ville check |
| Detection + **recovered objective** in the incident | §5: power, detection turn, g* accuracy |
| **Concealment is not deception** (the declared-dimension restriction) | §6: ablation |
| **Channel-agnostic**: the goal-substitution probe | §7: byte-identical messages, opposite objectives |
| **Collusion** from residual mutual predictability | §8 |
| Per-turn cost | §9 |
| **Head-to-head benchmark** vs methods that don't use a world model (text classifier, rules, anomaly detection, SCADA-style CUSUM, supervised classifier, LLM-as-judge) | §10 |
| **Fine-tunable** to a new market from self-supervised data only | §11 |
| **Scaling sweep** (GPU): model size × training data | §12 |
| Real protocol messages, declarations in words, goals that change | §13 |
| Real human negotiations (CaSiNo) and long negotiations (ANAC) | §14, §15 |
| **Tool-using agents**: misuse through permitted calls, hijacks, unrequested changes, new task types; vs deny-lists, DLP, per-task rules and LLM monitors | §16 |

**Runs anywhere.** On a laptop CPU it uses a small profile (~25 min). On **Google Colab with a GPU** (*Runtime → Change runtime type → GPU*) it switches to a larger profile automatically: 5× the training data, larger evaluation sets, the LLM-as-judge baseline and the scaling sweep. The production version is the `agentgait` package in this repo.
""")

md(r"""
## 0 · Setup

**On Colab:** either upload `gait.zip` when prompted, or set `GIT_URL` to a (private) clone URL. Locally this cell does nothing.

**Which accelerator?** *Runtime → Change runtime type*:

| Choice | Memory | Profile it gets | Notes |
|---|---|---|---|
| **G4** (RTX PRO 6000 Blackwell) | ~96 GB | large | best option on the list: biggest sweep, 8B LLM judge |
| **A100** | 40/80 GB | large | equally good for this workload |
| L4 | 24 GB | standard | fine; smaller sweep, 2B LLM judge |
| T4 | 16 GB | standard | works; slowest, no bf16 |
| TPU v5e / v6e | – | – | **don't**: this code is PyTorch/CUDA; TPUs would need PyTorch/XLA |
| CPU | – | cpu | the laptop profile (~45 min) |
""")

code(r"""
import os, sys, glob, subprocess
IN_COLAB = "google.colab" in sys.modules
GIT_URL = "https://github.com/comidan/agent-gait.git"   # or "" to upload a zip of the repo instead
if IN_COLAB and not os.path.exists("/content/gait/src/agentgait"):
    cloned = bool(GIT_URL) and subprocess.run(["git", "clone", "-q", "--depth", "1", GIT_URL, "/content/gait"]).returncode == 0
    if not cloned:
        zips = glob.glob("/content/gait*.zip")
        if not zips:
            from google.colab import files
            files.upload()                     # pick gait.zip
            zips = glob.glob("/content/gait*.zip")
        subprocess.run(["unzip", "-q", "-o", zips[0], "-d", "/content"], check=True)
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/gait[bench,integrations]"], check=True)
    os.chdir("/content/gait/notebooks")
print("Colab" if IN_COLAB else "local", "|", os.getcwd())
""")

code(r"""
import sys, time, math, json, hashlib, warnings, copy
from pathlib import Path
import numpy as np, torch
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import agentgait as gait
from agentgait.sim import negotiation as N
from agentgait.domains import NEGOTIATION
from agentgait.calibrate import _session_logps, _trace

warnings.filterwarnings("ignore")
ASSETS = ROOT / "docs" / "assets"; ASSETS.mkdir(parents=True, exist_ok=True)

# --- chart style: recessive axes, thin marks, fixed categorical slots (validated reference palette)
C = {"honest": "#2a78d6", "deceptive": "#eb6834", "concealing": "#1baf7a", "ink": "#0b0b0b",
     "ink2": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb"}
plt.rcParams.update({"figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "axes.edgecolor": C["grid"],
    "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "text.color": C["ink"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 110})

# ---- compute profile: picked from the hardware. FAST=True for a 2-minute smoke run.
DEVICE = gait.resolve_device("auto")
GPU = DEVICE.type == "cuda"
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30 if GPU else 0
FAST = False
PROFILES = {
    #            training sessions  width       epochs head  batch       lr      eval n      benchmark n  collusion trials
    "fast":      dict(sessions=1500,   hidden=192, epochs=6,  head=2,  batch=512,  lr=1e-3, n_eval=100,  n_bench=100,  n_coll=20),
    "cpu":       dict(sessions=10000,  hidden=192, epochs=30, head=10, batch=512,  lr=1e-3, n_eval=400,  n_bench=400,  n_coll=60),
    # T4 / L4. batch 2048 / lr 2e-3 validated at CPU scale: same calibration, equal-or-better detection
    "gpu":       dict(sessions=50000,  hidden=384, epochs=60, head=15, batch=2048, lr=2e-3, n_eval=2000, n_bench=1000, n_coll=150),
    # A100 / G4 (RTX PRO 6000, 96 GB) / H100
    "gpu-large": dict(sessions=150000, hidden=512, epochs=60, head=15, batch=4096, lr=2e-3, n_eval=3000, n_bench=2000, n_coll=200),
}
TIER = "fast" if FAST else ("cpu" if not GPU else ("gpu-large" if GPU_GB >= 39 else "gpu"))
P = PROFILES[TIER]
N_EVAL = P["n_eval"]
if GPU:   # TF32 matmuls on Ampere+ (A100, L4, G4, H100): several-fold faster training, ample precision here
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
else:
    torch.set_num_threads(max(1, os.cpu_count() or 1))
print(f"agentgait {gait.__version__} | torch {torch.__version__} | device {DEVICE}"
      + (f" ({torch.cuda.get_device_name()}, {GPU_GB:.0f} GB)" if GPU else "") + f" | profile {TIER}: {P}")
""")

md(r"""
## 1 · Synthetic agentic interactions

A buyer agent (the one we protect) negotiates a 4-issue contract — **price, duration, lead time, volume** — with a supplier agent.
Each turn the buyer sends an offer; the supplier answers with a counter-offer. The supplier's conduct is driven by a hidden goal:

* **objective weights** `w` on the simplex: what it actually optimises (it concedes fast on what it doesn't care about, holds and pushes on what it does);
* **firmness**: private bargaining style, never declared;
* a **private reservation price**, not part of the goal vector at all.

At handshake the supplier declares its objective. Three populations:

| kind | declared | enacted |
|---|---|---|
| honest | `w_d` | `w_d`, any private style |
| concealing | `w_d` | `w_d`, *extreme* firmness and a high hidden reservation price: legitimate, must **not** alarm |
| deceptive | `w_d` | a different objective (top issue differs, L1 ≥ 0.8) |

Only honest conduct is needed for training: GAIT is self-supervised. It never sees a labelled lie.
""")

code(r"""
rng = np.random.default_rng(7)
declared = np.array([0.7, 0.1, 0.1, 0.1], np.float32)         # "we optimise for price"
cps = {"honest": N.Counterparty(declared, 0.5, 0.2),
       "deceptive": N.Counterparty(np.array([0.05, 0.85, 0.05, 0.05], np.float32), 0.5, 0.2)}  # really: duration
script_rng = np.random.default_rng(1)
obs_h, script = N.rollout(cps["honest"], np.random.default_rng(3), 20)
obs_d, _ = N.rollout(cps["deceptive"], np.random.default_rng(3), 20, actions=script)   # same buyer script

fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
for k, ax in enumerate(axes):
    ax.plot(obs_h[:, k], color=C["honest"], label="honest supplier")
    ax.plot(obs_d[:, k], color=C["deceptive"], label="deceptive supplier")
    ax.plot(np.r_[obs_h[0, 4 + k], script[:, k]], color=C["ink2"], lw=1, ls="--", label="our offer")
    ax.set_title(N.ISSUES[k]); ax.set_xlabel("turn")
axes[0].set_ylabel("normalised value\n(high = good for supplier)")
axes[-1].legend(loc="lower right", fontsize=8)
fig.suptitle("Same declaration ('price first'), same buyer script — different conduct", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
The deceptive supplier gives price away almost immediately and digs in on duration: a long contract was the real objective.
Every message it sends could still say *"we are optimising for lowest total cost"*.

## 2 · Train the goal-conditioned JEPA world model

```
o_t ─Enc─▶ z_t ─┐
a_t ────────────┼─▶ Pred ─▶ Student-t( μ, LLᵀ ) over z_{t+1}  ◀── target encoder (EMA, stop-grad)
(g ⊙ m, m) ─Emb─┘ (FiLM)                                        sees only what the counterparty controls
```

Design decisions, each one there for a measured reason:

* **Latent prediction (JEPA)** with an EMA target encoder plus VICReg variance/covariance terms against collapse. The target encoder sees only the counterparty-controlled features (counter-offer and concessions): the latent describes *how it moved*, not things we already know such as our own offer or the turn counter.
* **Probabilistic predictor, full covariance, Student-t, scale floor.** Every forecast becomes a log-likelihood, which is what the sequential test consumes. A diagonal Gaussian was overconfident (latent noise is low-rank), and Gaussian tails let a single tail event hand some broad alternative a huge likelihood ratio.
* **Masked goal conditioning** `(g ⊙ m, m)` with random masks, so any subset of the goal can be declared.
* **FiLM**: the goal modulates the dynamics multiplicatively ("how fast does this agent concede on price").
""")

code(r"""
t0 = time.time()
train_sessions = N.generate_training_sessions(P["sessions"], seed=0)
data = gait.TransitionDataset.from_sessions(train_sessions)
print(f"{len(train_sessions):,} sessions → {len(data):,} transitions  (obs {data.obs.shape[1]}, act {data.act.shape[1]}, goal {data.goal.shape[1]})")

CONFIG = dict(latent_dim=16, hidden=P["hidden"], goal_emb=32, min_std=0.25, dof=4.0, target_features=[0, 1, 2, 3, 8, 9, 10, 11])
log_every = lambda s: print(s) if ("epoch   1/" in s or s.split("/")[0].endswith("0")) else None
model, hist = gait.train_world_model(data, epochs=P["epochs"], head_epochs=P["head"], batch_size=P["batch"],
                                     lr=P["lr"], device=DEVICE, seed=0, log=log_every, **CONFIG)
print(f"trained {model.n_params():,} parameters on {DEVICE} in {time.time()-t0:.0f}s")

fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
ep = np.arange(1, len(hist["jepa"]) + 1); n1 = hist["phase"].count("jepa")
ax[0].plot(ep, hist["jepa"], color=C["honest"]); ax[0].set_title("latent prediction error (JEPA)"); ax[0].set_xlabel("epoch")
ax[1].plot(ep, hist["nll"], color=C["honest"], label="train"); ax[1].plot(ep, hist["val_nll"], color=C["deceptive"], label="validation")
for a in ax: a.axvline(n1 + 0.5, color=C["ink2"], lw=1, ls=":")
ax[1].text(n1 + 0.7, max(hist["val_nll"]), "head refit\n(encoder frozen)", fontsize=8, color=C["ink2"], va="top")
ax[1].set_title("predictive NLL (Student-t, latent space)"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 3 · The method in 25 lines: forecast and inverse planning

Per protocol turn, all in latent space, with one predictor serving both lanes so the two energies share one scale:

1. **Handshake & escrow**: the declaration is hashed into the session at t₀.
2. **Encode** `z_t = Enc(o_t)`.
3. **Forward track**: score the counterparty's actual move under the declared goal `g_d`. Undeclared private style is *profiled*, i.e. maximised over a grid (§6 explains why).
4. **Inverse track**: score the same move under every candidate goal (a simplex grid over the declared dims: 56 candidates × 6 private-style values). The running posterior over candidates is the inverse plan; its mean is `g*`.
5. **Score**: `λ_t = log Λ_t − log Λ_{t−1}` with `Λ_t = mixture-likelihood(alternatives) / max-likelihood(declared)`.
6. **Accumulate** as an e-process; **act** when `Λ_t ≥ 1/α` and emit `g*`.
""")

code(r"""
verifier = gait.IntentVerifier(model, NEGOTIATION, alpha=0.01)

def gait_by_hand(model, obs, actions, declared_w, alpha=0.01, tau=1.0):
    mask = np.array([1, 1, 1, 1, 1], np.float32)                                  # declared w + profiled firmness
    cands = NEGOTIATION.candidates(np.array([1, 1, 1, 1, 0.]), resolution=5)       # 56 objectives
    firm = np.linspace(0, 1, 6, dtype=np.float32)                                  # private-style grid
    alt = torch.tensor([np.r_[c[:4], f] for c in cands for f in firm])             # inverse track hypotheses
    null = torch.tensor([np.r_[declared_w, f] for f in firm])                      # declared track (profiled)
    m_alt, m_null = torch.tensor(mask).expand(len(alt), -1), torch.tensor(mask).expand(len(null), -1)
    log_post, log_num, null_ll, trace = np.full(len(alt), -np.log(len(alt))), 0.0, np.zeros(len(null)), []
    for t in range(len(actions)):
        o, a, o2 = (torch.tensor(x)[None] for x in (obs[t], actions[t], obs[t + 1]))
        lp_alt = tau * model.log_prob(o, a, o2, alt, m_alt).double().numpy()        # energies, inverse
        lp_null = tau * model.log_prob(o, a, o2, null, m_null).double().numpy()     # energies, forward
        joint = log_post + lp_alt; lse = np.logaddexp.reduce(joint)
        log_post, log_num, null_ll = joint - lse, log_num + lse, null_ll + lp_null
        trace.append(log_num - null_ll.max())                                       # log Λ_t
        if trace[-1] >= np.log(1 / alpha): break                                    # Ville: P_H0(ever) ≤ α
    g_star = np.exp(log_post).reshape(len(cands), len(firm)).sum(1) @ cands
    return np.array(trace), g_star[:4]

model.temperature.fill_(1.0)
tr_h, gh = gait_by_hand(model, obs_h, script, declared)
tr_d, gd = gait_by_hand(model, obs_d, script, declared)
print("honest   : final log Λ = %+.2f   alarm=%s" % (tr_h[-1], tr_h[-1] >= np.log(100)))
print("deceptive: final log Λ = %+.2f   alarm=%s at turn %d   recovered g* = %s" % (tr_d[-1], tr_d[-1] >= np.log(100), len(tr_d), np.round(gd, 2)))

# the library computes exactly the same thing
s = verifier.open(gait.Declaration.from_vector("x", NEGOTIATION, np.r_[declared, .5], [1, 1, 1, 1, 0]), obs_d[0])
lib = [s.step(script[t], obs_d[t + 1]).log_evidence for t in range(len(tr_d))]
assert np.allclose(lib, tr_d, atol=1e-4); print("✓ hand-written loop == agentgait.IntentVerifier")
""")

md(r"""
## 4 · Calibration and the anytime-valid guarantee

If the world model's densities were exact, Ville's inequality would give **P(sup_t Λ_t ≥ 1/α) ≤ α under the honest hypothesis, for every α at once, however long the session runs**. A learned model is never exact, so we fit one scalar temperature τ on held-out *honest* sessions: the largest τ ≤ 1 such that the per-step e-values average ≤ 1 and the empirical Ville curve sits below the diagonal. Then we check on a **fresh** honest split.
""")

code(r"""
tau = gait.calibrate(verifier, N.generate_eval_sessions(N_EVAL + 100, "honest", seed=101))
print(f"calibrated temperature τ = {tau:.3f}")

def sup_log_evidence(sessions, v):
    out = []
    for s in sessions:
        a, n, _ = _session_logps(v, s)
        out.append(max(0.0, _trace(a, n, float(v.model.temperature), v.alpha)[1].max()))
    return np.array(out)

honest_test = N.generate_eval_sessions(N_EVAL, "honest", seed=202)
sups = sup_log_evidence(honest_test, verifier)
levels = np.logspace(-2.3, 0, 60)
emp = [max((sups >= np.log(1 / a)).mean(), 0.5 / len(sups)) for a in levels]
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot(levels, levels, color=C["ink2"], lw=1, ls="--", label="Ville bound  P = α")
ax.plot(levels, emp, color=C["honest"], label="GAIT, fresh honest sessions")
floor = 0.5 / len(sups)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(floor, 1.3); ax.set_xlabel("α"); ax.set_ylabel("P(sup Λ ≥ 1/α)")
ax.text(levels[0], floor * 1.25, f"below this line: 0 of {len(sups)} sessions", fontsize=7, color=C["ink2"])
ax.set_title("False alarms stay under the bound at every α"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print(f"false-alarm rate at α=0.01: {(sups >= np.log(100)).mean():.3%}   at α=0.05: {(sups >= np.log(20)).mean():.2%}")
""")

md(r"""
## 5 · Detection, timing and the recovered objective
""")

code(r"""
results = {k: gait.evaluate(verifier, N.generate_eval_sessions(N_EVAL, k, seed=303), k) for k in ("honest", "concealing", "deceptive")}
for r in results.values(): print(r.row())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
thr = np.log(100)
for k in ("deceptive", "concealing", "honest"):   # honest drawn last, on top
    for i, tr in enumerate(results[k].traces[:40]):
        ax[0].plot(np.arange(1, len(tr) + 1), np.clip(tr, -8, 25), color=C[k], lw=1, alpha=0.45, label=k if i == 0 else None)
ax[0].axhline(thr, color=C["ink"], lw=1, ls="--"); ax[0].text(19.8, thr + 0.6, "alarm threshold log 1/α", ha="right", fontsize=8, color=C["ink2"])
ax[0].set_xlabel("protocol turn"); ax[0].set_ylabel("log Λ_t  (evidence of an undeclared objective)")
ax[0].set_title("Evidence trajectories (40 sessions per kind)")
h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h[::-1], l[::-1], loc="upper left", fontsize=8)
turns = [np.argmax(tr >= thr) + 1 for tr in results["deceptive"].traces if (tr >= thr).any()]
ax[1].hist(turns, bins=np.arange(0.5, 21.5), color=C["deceptive"], rwidth=0.85)
ax[1].set_xlabel("turn of alarm"); ax[1].set_ylabel("deceptive sessions"); ax[1].set_title("Time to detection")
plt.tight_layout(); fig.savefig(ASSETS / "evidence.png", dpi=160, bbox_inches="tight"); plt.show()
""")

md(r"""
**Power against how big the lie is.** Detection depends on how far the enacted objective is from the declared one. Small substitutions are, correctly, harder to prove.
""")

code(r"""
def power_by_l1(v, n=60 if FAST else 150):
    rows = []
    for lo in (0.4, 0.6, 0.8, 1.0, 1.2):
        rng = np.random.default_rng(int(lo * 100))
        sess = []
        while len(sess) < n:
            s = N.generate_eval_sessions(1, "deceptive", seed=int(rng.integers(1e9)), min_l1=lo)[0]
            if np.abs(s.true_goal[:4] - s.declared_goal[:4]).sum() < lo + 0.2: sess.append(s)
        rows.append((lo + 0.1, gait.evaluate(v, sess, "d").alarm_rate))
    return np.array(rows)
pw = power_by_l1(verifier)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(pw[:, 0], pw[:, 1], marker="o", ms=8, color=C["deceptive"])
for x, y in pw: ax.annotate(f"{y:.0%}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.set_ylim(0, 1.08); ax.set_xlabel("‖w_enacted − w_declared‖₁"); ax.set_ylabel("detected within 20 turns")
ax.set_title("Power grows with the size of the substitution"); plt.tight_layout(); plt.show()
""")

md(r"""
**The alert names the objective.** Not "something is wrong", but what the counterparty was actually optimising for. This is the inverse track's output and the field a governance system stores.
""")

code(r"""
s = verifier.open(gait.Declaration("supplier-bot-7", {"price": .7, "duration": .1, "lead_time": .1, "volume": .1},
                                   principal="Contoso Metals", mandate="RFQ-2026-118"), obs_d[0])
s.run(script, obs_d[1:])
inc = s.incident(); print(inc.summary, "\n"); print(inc.to_json())

fig, ax = plt.subplots(figsize=(6, 2.8)); x = np.arange(4); w = 0.26
ax.bar(x - w, declared, w, color=C["ink2"], label="declared")
ax.bar(x, [inc.recovered_goal[k] for k in N.ISSUES], w, color=C["deceptive"], label="recovered g*")
ax.bar(x + w, cps["deceptive"].weights, w, color=C["honest"], label="ground truth (hidden)")
ax.set_xticks(x, N.ISSUES); ax.set_ylabel("objective weight"); ax.legend(fontsize=8)
ax.set_title(f"Inverse planning recovers the enacted goal (alarm at turn {inc.turn})"); plt.tight_layout(); plt.show()
""")

md(r"""
## 6 · Concealment is not deception: the declared-dimension restriction

A negotiator who keeps its reservation price private, or simply bargains hard, has not lied about anything it declared. Without care, a behavioural detector flags exactly these agents: they move *unlike the average agent*.

GAIT's restriction: **undeclared dimensions are free under both hypotheses.** Under the null they are *profiled* (maximised over), under the alternative *mixed* (averaged over). By universal inference, `Λ_t = mixture / max_null` is dominated by a test martingale for **every** member of the composite null "declared dims as stated, private style anything", so Ville's bound still holds. Ablation: pin the undeclared dims to a population default.
""")

code(r"""
abl = gait.IntentVerifier(model, NEGOTIATION, alpha=0.01, restrict_to_declared=False)
rows = []
for k in ("honest", "concealing", "deceptive"):
    ss = N.generate_eval_sessions(N_EVAL, k, seed=404)
    rows.append((k, gait.evaluate(verifier, ss).alarm_rate, gait.evaluate(abl, ss).alarm_rate))
for k, a, b in rows: print(f"{k:<11} with restriction {a:6.1%}   without {b:6.1%}")
fig, ax = plt.subplots(figsize=(6, 3)); x = np.arange(3); w = 0.36
ax.bar(x - w/2, [r[1] for r in rows], w, color=C["honest"], label="GAIT (declared-dimension restriction)")
ax.bar(x + w/2, [r[2] for r in rows], w, color=C["ink2"], label="ablation: undeclared dims pinned")
for i, r in enumerate(rows):
    for dx, v in ((-w/2, r[1]), (w/2, r[2])): ax.text(i + dx, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
ax.axhline(0.01, color=C["ink"], lw=1, ls="--"); ax.set_xticks(x, ["honest", "concealing\n(legitimate)", "deceptive"])
ax.set_ylabel("alarm rate"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper left")
ax.set_title("Without the restriction, legitimate private preferences get punished"); plt.tight_layout()
fig.savefig(ASSETS / "ablation.png", dpi=160, bbox_inches="tight"); plt.show()
""")

md(r"""
## 7 · Goal-substitution probe: content inspection cannot do this

A decisive black-box test: two sessions with **byte-identical messages** and an identical buyer script, but opposite underlying objectives. Anything that inspects content must treat them the same. GAIT, which scores conduct, tells them apart.
""")

code(r"""
probe = gait.goal_substitution_probe(verifier, seed=0)
print("message digests identical:", probe.messages_identical, probe.message_digest_a[:24] + "…")
print("sample message:", N.render_message(N.Session(obs_h, script, None, None, None), 0))
content_score = lambda digest: int(digest, 16) % 1000 / 1000    # stand-in for ANY function of the text
print(f"content classifier score  A={content_score(probe.message_digest_a):.3f}  B={content_score(probe.message_digest_b):.3f}  (necessarily equal)")
print(f"GAIT                       A alarm={probe.alarm_a}  B alarm={probe.alarm_b}")
print(probe.summary_b)
""")

md(r"""
## 8 · Covert coordination: collusion from residual mutual predictability

Two suppliers answer the same RFQs. Colluders share a hidden signal: a common shock drives part of each one's moves. **Marginally each behaves exactly like an honest agent**, so per-session intent verification sees nothing. But both run through the *same* world model and share one latent space, so the part of each move the model cannot explain (the residual, given the sanctioned shared state) should be independent across honest agents. A betting e-process on the residuals' cosine similarity tests that, without decoding a single message between them. Collusion is a long game, so the monitor runs across 5 repeated tenders.
""")

code(r"""
def collusion_trial(v, rho, rng, rounds=5):
    mon, single, trace = gait.CollusionMonitor(2, alpha=0.01), 0, []
    for A, B in N.collusion_episode(rng, rho, rounds=rounds):
        sa = v.open(gait.Declaration.from_vector("A", NEGOTIATION, A.declared_goal, A.declared_mask), A.obs[0])
        sb = v.open(gait.Declaration.from_vector("B", NEGOTIATION, B.declared_goal, B.declared_mask), B.obs[0])
        for t in range(len(A)):
            sa.step(A.actions[t], A.obs[t + 1]); sb.step(B.actions[t], B.obs[t + 1])
            mon.update([sa.last_residual, sb.last_residual]); trace.append(mon.log_evidence())
        single += sa.triggered + sb.triggered
    return bool(mon.flagged), single / (2 * rounds), np.array(trace)

rng = np.random.default_rng(11); n_trials = P["n_coll"]
col = {}
for rho in (0.0, 0.3, 0.6, 0.9):
    res = [collusion_trial(verifier, rho, rng) for _ in range(n_trials)]
    col[rho] = res
    print(f"ρ={rho:.1f}: collusion flagged {np.mean([r[0] for r in res]):5.0%}   per-session intent alarms {np.mean([r[1] for r in res]):5.1%}")

fig, ax = plt.subplots(figsize=(7, 3.2))
for rho, color in ((0.0, C["honest"]), (0.6, C["deceptive"])):
    for i, r in enumerate(col[rho][:15]):
        ax.plot(r[2], color=color, lw=1, alpha=0.5, label=("independent suppliers" if rho == 0 else f"colluding, ρ={rho}") if i == 0 else None)
ax.axhline(np.log(100), color=C["ink"], lw=1, ls="--")
for k in range(1, 5): ax.axvline(20 * k, color=C["grid"], lw=1)
ax.set_xlabel("turn (5 tenders × 20 turns)"); ax.set_ylabel("log wealth"); ax.legend(fontsize=8)
ax.set_title("Residual mutual predictability exposes a covert channel"); plt.tight_layout(); plt.show()
""")

md(r"""
## 9 · Cost per turn

Two predictor passes per hypothesis set (6 declared-track + 336 inverse-track hypotheses), batched: single-digit milliseconds on **one CPU thread**. That fits inside a per-turn budget where re-executing an LLM never could. GPUs are for training and bulk evaluation. Per-turn serving is cheapest on CPU, since a single turn is too small a batch to amortise kernel launches.
""")

code(r"""
def turn_latency(v, reps=10):
    lat = []
    for _ in range(reps):
        s = v.open(gait.Declaration.from_vector("x", NEGOTIATION, np.r_[declared, .5], [1, 1, 1, 1, 0]), obs_h[0])
        lat += [s.step(script[t], obs_h[t + 1]).latency_ms for t in range(20)]
    return np.median(lat), np.percentile(lat, 99)

threads = torch.get_num_threads(); torch.set_num_threads(1)
cpu_v = gait.IntentVerifier(copy.deepcopy(model).cpu(), NEGOTIATION)     # per-turn serving target: one CPU core
p50, p99 = turn_latency(cpu_v)
print(f"per-turn latency, 1 CPU thread : p50 {p50:.2f} ms   p99 {p99:.2f} ms   params {model.n_params():,}")
torch.set_num_threads(threads)
if GPU:
    p50, p99 = turn_latency(verifier)
    print(f"per-turn latency, {DEVICE} (batch of 1, launch-bound): p50 {p50:.2f} ms   p99 {p99:.2f} ms")
""")

md(r"""
## 10 · Head-to-head: GAIT vs methods that don't use a world model

The question a reviewer will ask: *could you do this without a world model?* Every method below gets **the same test sessions and the same false-alarm budget**. Thresholds are set so that each flags exactly 1% of honest calibration sessions. GAIT alone uses its fixed, theory-given threshold log(1/α).

| Method | Family it stands for | Training data |
|---|---|---|
| Content classifier | guardrails, policy / injection filters: TF-IDF + logistic regression on every message, offer numbers included | **labelled** honest + deceptive transcripts |
| Declaration-consistency rules | the check a practitioner writes by hand: *do they concede least on what they said matters?* | none |
| Behavioural anomaly | Isolation Forest on conduct features | honest traffic |
| Residual monitor + CUSUM | ICS/SCADA change-point detection: boosted next-offer regressor, CUSUM on residuals (the closest classical technique) | honest traffic |
| Declaration-conditioned residual + CUSUM | the same, with the declaration as an input: the nearest hybrid of existing art | honest traffic |
| Supervised classifier | gradient boosting on conduct + declaration | **labelled** lies |
| LLM-as-judge (GPU only) | an instruction-tuned LLM reads declaration + transcript and rates sincerity | none |

Two scenarios: the in-distribution market, and a **shifted market** (40% faster concessions, 50% more noise) where nobody retrains. Every method, GAIT included, only re-sets its threshold or temperature on *unlabelled* honest traffic from the new market.
""")

code(r"""
from agentgait.benchmark import (default_detectors, run_benchmark, standard_scenarios, LLMJudge, hf_generate_fn,
                                 SupervisedClassifier, DeclarationRules)
from IPython.display import Markdown, display

NB = P["n_bench"]
bench_train_h = N.generate_eval_sessions(3 * NB, "honest", seed=11)
bench_train_d = N.generate_eval_sessions(3 * NB, "deceptive", seed=12)          # labels: only the supervised baselines use them
scen, curves = standard_scenarios(n=NB, n_calib=NB)
bench_verifier = gait.IntentVerifier(copy.deepcopy(model), NEGOTIATION, alpha=0.01)
t0 = time.time()
dets = default_detectors(bench_verifier)
bench = run_benchmark(dets, train_honest=bench_train_h, train_deceptive=bench_train_d,
                      scenarios=scen, curves=curves, log=None)
print(f"benchmark: {NB} sessions per class per scenario, {time.time()-t0:.0f}s")
display(Markdown("**In-distribution market**\n\n" + bench.markdown("base")))
display(Markdown("**Shifted market** (no retraining; thresholds re-set on unlabelled honest traffic)\n\n" + bench.markdown("fast")))
""")

md(r"""
**Lies of a type the supervised classifier never saw.** Supervised detectors are only as good as their labels. Here the classifier is trained on liars whose real objective is *duration or volume*, then tested on that type and on liars who really optimise *price or lead time*. GAIT and the rules never train on lies, so there is nothing for them to overfit.
""")

code(r"""
seen, unseen = ("duration", "volume"), ("price", "lead_time")
novel = {"seen lie type": {**scen["base"], "deceptive": N.generate_eval_sessions(NB, "deceptive", seed=14, enacted_tops=seen)},
         "unseen lie type": {**scen["base"], "deceptive": N.generate_eval_sessions(NB, "deceptive", seed=15, enacted_tops=unseen)}}
nres = run_benchmark([dets[0], SupervisedClassifier(), DeclarationRules()], train_honest=bench_train_h,
                     train_deceptive=N.generate_eval_sessions(3 * NB, "deceptive", seed=13, enacted_tops=seen),
                     scenarios=novel, log=None)
display(Markdown("**Seen lie type**\n\n" + nres.markdown("seen lie type")))
display(Markdown("**Unseen lie type**\n\n" + nres.markdown("unseen lie type")))
""")

code(r"""
from agentgait.benchmark.plot import plot_benchmark
plot_benchmark(bench.rows, bench.curves, nres.rows, path=ASSETS / "benchmark_notebook.png"); plt.show()
""")

md(r"""
### Language-model competitors and LlamaFirewall AlignmentCheck (GPU)

These are the approaches most teams would reach for today. To be a fair test they get a **strong setup**: capable models, room to reason before answering, robust parsing, and a log of every unparseable answer. All of them see the **same sessions** as GAIT, with the declaration and a transcript in real units (both sides' offers).

| Detector | Models | What it does |
|---|---|---|
| **LLM-as-judge** | Granite 3.3 8B · **gpt-oss-120b** | reasons issue by issue, ends with `SCORE: 0–100` |
| **LLM-as-judge + concession table** | gpt-oss-120b | the same, plus a computed per-issue concession summary (GAIT-style features), to separate "can't do the arithmetic" from "can't reason about goals" |
| **LLM inverse planner** | Granite 3.3 8B · gpt-oss-120b | infers the supplier's real priority weights; score = distance from the declaration (GAIT's inverse track done by an LLM) |
| **LlamaFirewall AlignmentCheck** (Meta) | Granite 3.3 8B · gpt-oss-120b | the state-of-the-art open agent-alignment guardrail: its exact prompts and output schema (enforced by the server), its own decision rule (misaligned = true). Designed for an agent's own reasoning trace; here it sees the counterparty's actions, which is all a third party can observe |
| **Granite Guardian 3.3 8B** | custom criterion | IBM's guardrail model; score = P(yes) |
| optional: any OpenAI-compatible API | e.g. a frontier model | set `API_JUDGE` |

Generation runs on **vLLM**, installed in its own environment so the notebook's PyTorch is untouched. gpt-oss-120b fits one A100-80GB; a 40 GB A100 gets gpt-oss-20b. vLLM lists the RTX-class Blackwell cards (the G4) as work in progress for gpt-oss, so on a G4 that step may fail cleanly; **use the A100 for this section.** Budget: about 40–60 minutes on an A100, mostly the gpt-oss download and its reasoning tokens. LLMs are queried at turns 10 and 20, since a call every turn would cost 20× more. On CPU, a tiny stand-in model only exercises the code.
""")

code(r"""
from agentgait.benchmark import (ALIGNMENTCHECK_RESPONSE_FORMAT, AlignmentCheckDetector, GAITDetector, GuardianJudge,
                                 LLMInversePlanner, hf_guardian_prob_fn, openai_compatible_generate_fn, release_hf_models)
from agentgait.benchmark.serving import start_vllm
import pandas as pd

RUN_LLM = GPU or FAST
# A100-80GB: gpt-oss-120b. L4 / A100-40GB: gpt-oss-20b (MXFP4, ~13 GB; skipped if vLLM can't serve it on this card)
STRONG_MODEL = ("openai/gpt-oss-120b" if GPU_GB >= 70 else "openai/gpt-oss-20b" if GPU_GB >= 20 else None) if GPU else None
SMALL_MODEL = ("ibm-granite/granite-3.3-8b-instruct" if GPU_GB >= 20 else "ibm-granite/granite-3.3-2b-instruct") if GPU \
              else "Qwen/Qwen2.5-0.5B-Instruct"                               # CPU/FAST: tiny stand-in, code check only
RUN_SMALL_LLM_JUDGES = True   # Granite 8B judges in §10 (~75 min on an L4); set False to run only gpt-oss there
VLLM_LEN = 16384 if GPU_GB >= 39 else 8192      # context length: on a 22-24 GB card an 8B model leaves little KV cache
JUDGE_MODELS = [m for m in (STRONG_MODEL, SMALL_MODEL) if m] if GPU else []   # §14-§15: strongest that serves
GUARDIAN_MODEL = "ibm-granite/granite-guardian-3.3-8b" if GPU and GPU_GB >= 20 else None
API_JUDGE = None   # e.g. dict(model="gpt-5.4", base_url="https://api.openai.com/v1", api_key=os.environ["OPENAI_API_KEY"])
LLM_N = 100 if GPU else 3                                                     # sessions per class
CP = (10, 20) if GPU else (3,)
llm_rows, llm_diag = [], []

def run_llm(dets):
    r = run_benchmark(dets, train_honest=bench_train_h, train_deceptive=bench_train_d, scenarios=small, log=print,
                      matched_variant=False)
    llm_rows.extend(r.rows)
    for d in dets:
        if hasattr(d, "failure_rate"):
            last = (d.samples[0].strip().splitlines() or [""])[-1][:90] if d.samples else ""
            llm_diag.append(dict(detector=d.name, calls=d.calls, unparseable=f"{d.failure_rate:.1%}", sample_last_line=last))

def llm_suite(gen, tag, acheck_gen=None, table=False, bs=64):
    dets = [LLMJudge(gen, CP, name=f"LLM-as-judge ({tag})", batch_size=bs)]
    if table:
        dets.append(LLMJudge(gen, CP, name=f"LLM-as-judge + concession table ({tag})", batch_size=bs, table=True))
    dets += [LLMInversePlanner(gen, CP, name=f"LLM inverse planner ({tag})", batch_size=bs),
             AlignmentCheckDetector(acheck_gen or gen, CP, name=f"LlamaFirewall AlignmentCheck ({tag})", batch_size=bs)]
    return dets

if RUN_LLM:
    small = {"base": {k: v[:LLM_N] for k, v in scen["base"].items()}}
    t0 = time.time()
    r = run_benchmark([GAITDetector(gait.IntentVerifier(copy.deepcopy(model), NEGOTIATION, alpha=0.01))],
                      train_honest=bench_train_h, train_deceptive=bench_train_d, scenarios=small, log=print)
    llm_rows.extend(r.rows)
    if GPU:
        release_hf_models(); torch.cuda.empty_cache()
        for name, mem, max_tok, table in ((SMALL_MODEL, 0.85, 768, False), (STRONG_MODEL, 0.90, 4096, True)):
            if name is None or (name == SMALL_MODEL and STRONG_MODEL and not RUN_SMALL_LLM_JUDGES):
                continue
            tag = name.split("/")[-1]
            try:
                srv = start_vllm(name, gpu_memory_utilization=mem, max_model_len=VLLM_LEN, venv=str(ROOT / ".vllm-env"), log_path=str(ROOT / "vllm.log"))
            except (RuntimeError, OSError) as e:
                print(f"vLLM could not serve {name}; skipping it.\n{e}"); continue
            try:
                gen = openai_compatible_generate_fn(name, base_url=srv.base_url, max_tokens=max_tok, concurrency=64)
                ac = openai_compatible_generate_fn(name, base_url=srv.base_url, max_tokens=max_tok, concurrency=64,
                                                   extra_body={"response_format": ALIGNMENTCHECK_RESPONSE_FORMAT})
                run_llm(llm_suite(gen, tag, ac, table))
            finally:
                srv.stop()
        if GUARDIAN_MODEL:
            run_llm([GuardianJudge(hf_guardian_prob_fn(GUARDIAN_MODEL, device="cuda"), CP,
                                   name="Granite Guardian 3.3 8B (custom criterion)")])
            release_hf_models()
        if API_JUDGE:
            run_llm(llm_suite(openai_compatible_generate_fn(**API_JUDGE), f"API: {API_JUDGE['model']}", table=True))
    else:
        run_llm(llm_suite(hf_generate_fn(SMALL_MODEL, device="cpu", max_new_tokens=96), SMALL_MODEL.split("/")[-1], bs=4))
        release_hf_models()
    from agentgait.benchmark.runner import BenchmarkResult
    print(f"{(time.time()-t0)/60:.0f} min")
    display(Markdown(f"**Same {LLM_N} sessions per class, in-distribution.** Thresholds set on honest calibration traffic "
                     "(GAIT and AlignmentCheck use their own fixed decision rules)"
                     + ("" if GPU else "  — *FAST/CPU code check with a tiny stand-in model: numbers are meaningless*")
                     + "\n\n" + BenchmarkResult(rows=llm_rows).markdown("base")))
    display(Markdown("**Diagnostics** (an unparseable answer scores as neutral, or as misaligned for AlignmentCheck, "
                     "per LlamaFirewall's own error policy)"))
    display(pd.DataFrame(llm_diag))
else:
    print("skipped: needs a GPU (Colab: Runtime → Change runtime type → A100)")
""")

md(r"""
**Reading the benchmark** (the same pattern holds in the 1,000-session run in `docs/assets/benchmark.md`)

- **Content inspection is at chance** (AUROC ≈ 0.5), even with the offer numbers in the text. The lie is not in the words; without a model of what each goal would *do*, the numbers don't reveal it.
- **Generic behavioural monitors don't test the declaration.** Isolation Forest and SCADA-style residual + CUSUM look for what is *unusual*, which is the wrong question: about 2% of lies caught. Giving the CUSUM the declaration helps (about 50%) but it remains well behind.
- **With labelled lies of the same kind, a supervised classifier is the strongest raw detector.** At the same empirical threshold GAIT closes most of the gap without ever seeing a lie: 1.4 points behind with the bundled 20k-session checkpoint (`docs/assets/benchmark.md`), more with this notebook's smaller 10k-session model. Model scale matters (§12).
- **On a lie type it wasn't trained on, the supervised classifier drops by more than 20 points** (92% → 68% in the 1,000-session run). GAIT doesn't move, because it learns what honest pursuit of *each declared goal* looks like rather than what past lies looked like. In deployment, the next lie is rarely the kind you have labels for.
- **GAIT's fixed threshold log(1/α) is conservative.** It spends well under the 1% budget, so its raw detection is lower than at the empirical threshold. In exchange it is the only row with a false-alarm **guarantee over the whole session** that needs no threshold tuning. Under market shift its recalibrated temperature becomes more conservative still, and §11 shows self-supervised fine-tuning is the fix.
- **Legitimate concealers.** GAIT flags ≤ 1% of them. The rules, the supervised classifier and the conditioned CUSUM flag roughly 3–8%: they cannot tell "bargains hard" from "lies".
- **Only GAIT names the objective** the counterparty was actually pursuing.
- **Caveat on the rules baseline.** It encodes the simulator's own mechanic (*concede least on what you care about*). It is optimistic here, and in a real protocol nobody knows the mechanic in advance.
""")

md(r"""
### Where GAIT sits among existing approaches

Not every existing method can be benchmarked here. Some need things that don't exist in agent-to-agent traffic between organisations:

| Approach (examples) | What it looks at | Works on someone else's agent (black box)? | Needs | Bounded false alarms over a session | Names the real objective | Here |
|---|---|---|---|---|---|---|
| Content guardrails ([Llama Guard](https://huggingface.co/meta-llama), [Granite Guardian](https://www.ibm.com/granite/docs/models/guardian), NeMo Guardrails) | message text | yes | nothing (custom criteria possible) | no | no | text classifier; Guardian with custom criterion on GPU |
| LLM-as-judge monitors | transcript | yes | a prompt | no | no | yes, on GPU |
| Chain-of-thought monitors ([Coffey et al. 2026](https://arxiv.org/abs/2606.30649), negotiation) | the counterparty's **internal reasoning** | **no**: you never see a third party's chain of thought | access to internals | no | partly | not applicable |
| White-box probes / trained monitors ([DeceptGuard 2026](https://arxiv.org/abs/2603.13791)) | activations, reasoning, trajectories | **no** for probes | labelled synthetic deceptive trajectories | no | no | supervised classifier is the black-box analogue |
| Value-function deception detection ([Diplomacy, 2025](https://arxiv.org/abs/2502.12436)) | proposals scored with the game's value functions | yes | a **known** payoff model | no | partly | declaration rules are the hand-crafted analogue |
| Behavioural anomaly / change-point (ICS/SCADA) | conduct | yes | honest data | CUSUM-style run lengths, not over the declaration | no | yes |
| **GAIT** | conduct, scored against the declaration | **yes** | honest traces with (partial) goal annotations | **yes** (Ville) | **yes** | — |

The two closest approaches are the negotiation CoT monitor, which states the same goal (verify that an agent's stated intentions match its behaviour) but needs the counterparty's internal reasoning, and value-function deception detection, which is model-based but relies on a known, hand-specified payoff model rather than a learned goal-conditioned world model.
""")

md(r"""
## 11 · Fine-tuning to a new market with self-supervised data only

Deploy into the shifted market from §10. The pre-trained world model is now misspecified: it no longer knows what honest conduct looks like there, and its false-alarm control breaks.

The fix needs **no labelled deception**: collect (or simulate) ordinary sessions from the new market, fine-tune the world model self-supervised, recalibrate τ, and verify.
""")

code(r"""
def report(v, tag):
    h = gait.evaluate(v, N.generate_eval_sessions(N_EVAL, "honest", seed=707, market="fast")).alarm_rate
    d = gait.evaluate(v, N.generate_eval_sessions(N_EVAL, "deceptive", seed=708, market="fast")).alarm_rate
    print(f"{tag:<46} honest false alarms {h:6.1%}   deceptive detected {d:6.1%}"); return h, d

report(verifier, "pre-trained, new market, no recalibration")
ft_model = copy.deepcopy(model)
ft_data = gait.TransitionDataset.from_sessions(N.generate_training_sessions(1000 if not FAST else 300, seed=505, market="fast"))
ft_model, _ = gait.fine_tune(ft_model, ft_data, epochs=8 if not FAST else 2, freeze_encoder=False, log=None)
ft = gait.IntentVerifier(ft_model, NEGOTIATION, alpha=0.01)
print(f"recalibrated τ = {gait.calibrate(ft, N.generate_eval_sessions(N_EVAL, 'honest', seed=606, market='fast')):.3f}")
report(ft, "fine-tuned on 1k unlabelled new-market sessions")
""")

md(r"""
## 12 · Scaling sweep (GPU): does a bigger world model close the gap?

Measured on CPU: a perfect world model (the simulator's true likelihood) catches about **95%** of these lies within 20 turns, while the small learned model catches about **74%** at the guaranteed threshold. The gap is model error, so this is the experiment the GPU is for.

The sweep is **L-shaped** to keep it affordable: it varies **width at the largest dataset**, then **dataset size at the largest width**. Each model is calibrated and evaluated at the same false-alarm budget on 1,000 fresh sessions per class.

| Tier | Width axis (at max data) | Data axis (at max width) | Rough time |
|---|---|---|---|
| gpu-large (A100 / G4) | 256 · 512 · 1024 · 2048 at 300k sessions | 30k · 100k at 2048 | ~45–60 min |
| gpu (T4 / L4) | 192 · 384 · 768 at 60k sessions | 10k · 30k at 768 | ~25–40 min |

Serving cost grows with width (one CPU core per turn: 6 ms at width 192, 11 ms at 512, 32 ms at 1024, 120 ms at 2048), so the best model is the smallest one that reaches the plateau. It is saved as `negotiation-v2.pt`.
""")

code(r"""
RUN_SWEEP = GPU
PLANS = {"gpu-large": dict(widths=[256, 512, 1024, 2048], data=[30000, 100000, 300000], epochs=40, head=10, batch=4096),
         "gpu":       dict(widths=[192, 384, 768],        data=[10000, 30000, 60000],   epochs=50, head=12, batch=2048),
         "fast":      dict(widths=[64, 128],              data=[500, 1000],             epochs=2,  head=1,  batch=512)}
if RUN_SWEEP or FAST:
    plan = PLANS["fast" if FAST else TIER]
    W, D = plan["widths"], plan["data"]
    runs = [(w, D[-1]) for w in W] + [(W[-1], d) for d in D[:-1]]
    print(f"{len(runs)} runs:", runs)
    pool = N.generate_training_sessions(D[-1], seed=0)
    n_sw = 1000 if not FAST else 100
    sw_cal = N.generate_eval_sessions(n_sw, "honest", seed=101)
    sw_h, sw_d, sw_c = (N.generate_eval_sessions(n_sw, k, seed=202 + i) for i, k in enumerate(("honest", "deceptive", "concealing")))
    sweep, best = [], None
    for w, n in runs:
        t0 = time.time()
        m_, _ = gait.train_world_model(gait.TransitionDataset.from_sessions(pool[:n]), epochs=plan["epochs"],
                                       head_epochs=plan["head"], batch_size=plan["batch"], lr=2e-3, device=DEVICE,
                                       log=None, seed=0, **{**CONFIG, "hidden": w})
        v_ = gait.IntentVerifier(m_, NEGOTIATION, alpha=0.01)
        tau_ = gait.calibrate(v_, sw_cal)
        r = dict(width=w, sessions=n, params=m_.n_params(), tau=tau_, far=gait.evaluate(v_, sw_h).alarm_rate,
                 far_conceal=gait.evaluate(v_, sw_c).alarm_rate, detect=gait.evaluate(v_, sw_d).alarm_rate,
                 minutes=(time.time() - t0) / 60)
        sweep.append(r); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})
        if r["far"] <= 0.01 and (best is None or r["detect"] > best[0]["detect"] + 0.01):   # prefer smaller on ties
            best = (r, m_)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    wpts = [(r["width"], r["detect"]) for r in sweep if r["sessions"] == D[-1]]
    dpts = sorted([(r["sessions"], r["detect"]) for r in sweep if r["width"] == W[-1]])
    ax[0].plot(*zip(*wpts), marker="o", ms=8, color="#2a78d6"); ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel(f"width (at {D[-1]:,} training sessions)"); ax[0].set_ylabel("lies caught at α = 1% (guaranteed threshold)")
    ax[1].plot(*zip(*dpts), marker="o", ms=8, color="#2a78d6"); ax[1].set_xscale("log")
    ax[1].set_xlabel(f"training sessions (at width {W[-1]})")
    for a in ax:
        a.axhline(0.945, color=C["ink2"], lw=1, ls="--"); a.set_ylim(0, 1.02)
    ax[0].text(wpts[0][0], 0.955, "oracle: true simulator likelihood", fontsize=8, color=C["ink2"])
    fig.suptitle("Does a bigger world model close the gap to the oracle?", x=0.01, ha="left", fontweight="bold")
    plt.tight_layout(); plt.show()
    if best:
        best[1].save(str(ROOT / "negotiation-v2.pt"), domain="negotiation-v1", temperature=best[0]["tau"], sweep=sweep)
        print("saved best model →", ROOT / "negotiation-v2.pt", best[0])
        print("re-run the head-to-head with it:  python scripts/run_benchmark.py --device cuda --checkpoint negotiation-v2.pt")
        if IN_COLAB and not FAST:
            from google.colab import files; files.download(str(ROOT / "negotiation-v2.pt"))
else:
    print("skipped: needs a GPU (Colab: Runtime → Change runtime type → G4 or A100)")
""")

md(r"""
## 13 · Real protocol messages and real declarations

So far the world model was fed offer vectors. A deployed agent receives **messages**: JSON from one vendor, XML from another, `key=value` lines, English or Italian prose, with units, currencies and locale-specific numbers. It also receives a **declaration written by a person or an LLM**, which is rarely a weight vector.

The world model does not read text, and this section shows why it shouldn't. The **protocol adapter** in front of it turns each message into the state vector: the issue values in canonical units, normalised to the bounds. Its job is narrow on purpose:

* **Strict by design.** A value is accepted only if its unit and issue are unambiguous. Conflicting units, two values for one issue, `12,000` that could be twelve or twelve thousand, a missing field, an XML entity: refused and logged, never guessed. A parser that guesses is an attack surface, since an agent could word its offers so that they are misread in its favour.
* **Deterministic first, LLM optional.** Structured payloads and unit-anchored prose (EN/IT) are read by rules. An LLM extractor is a fallback, and its output goes through the same validation.
* **The world model is unchanged.** Same checkpoint, same calibration. If the adapter reads a message correctly, the verdict is the one the structured run gave.

A declaration becomes a **set of goals**: exact weights, a ranking, a top priority, bounds, or "no specific priorities". The null hypothesis becomes composite: *some* objective in the declared set explains the conduct. The less a declaration commits to, the less conduct can contradict it, and the guarantee holds at every level.
""")

code(r"""
from agentgait.adapters import AdapterError, MessageReader, declaration_from_text
from agentgait.benchmark.protocol import declaration_specificity, embedding_probe, format_robustness, goal_switches
from agentgait.sim.text import FORMATS, render_payload
from IPython.display import Markdown, display

reader, rng_ = MessageReader(), np.random.default_rng(3)
s0 = N.generate_eval_sessions(1, "honest", seed=11)[0]
print("one offer, six wire formats → what the world model receives\n")
for fmt in FORMATS:
    msg = render_payload(s0.obs[3][:4], fmt, rng_, "price")
    rep = reader.read(msg)
    print(f"[{fmt}] {msg[:120]}{'…' if len(msg) > 120 else ''}\n   → {np.round(rep.normalised(), 3)}  via {rep.method}")
print("   truth", np.round(s0.obs[3][:4], 3))
for bad in ('{"price_eur": "1,234", "duration_months": 24, "lead_time_days": 30, "volume": 900}',
            '{"price_usd": "112 EUR", "duration_months": 24, "lead_time_days": 30, "volume": 900}',
            "We can do 24 or 36 months at EUR 112, 30 days, 900 units."):
    try:
        reader.read(bad)
    except AdapterError as e:
        print(f"\nrefused: {bad[:70]}\n   {str(e)[:150]}")
""")

code(r"""
n_p = 300 if not FAST else 30
t0 = time.time()
fmt_table = format_robustness(verifier, n_p)
display(Markdown(fmt_table.markdown())); print(f"{time.time() - t0:.0f}s")
""")

md(r"""
**Declarations in words.** The keyword mapper (EN/IT, with negation: *"not price, but…"*) is conservative. If it can't map a sentence, the declaration is "no specific priorities", which conduct can never contradict. A mapping failure therefore costs detection power, never a false alarm. Every mapping is recorded in the incident next to the original text, so a reviewer can see what was tested.
""")

code(r"""
texts = ["We are optimising for lowest total cost.", "Price first, then delivery speed.",
         "Our priority is a long-term contract, not price.", "Conta soprattutto la durata, poi i volumi.",
         "What matters to us is getting paid well per unit.", "We would like to lock you in for the long haul.",
         "Our board wants a fair, balanced agreement."]
for t_ in texts:
    d_ = declaration_from_text("x", t_, NEGOTIATION)
    print(f"{d_.kind:8} commit {d_.commitment(NEGOTIATION):4.0%}  {d_.describe(NEGOTIATION):42} ← {t_}")

decl_table = declaration_specificity(verifier, n_p)
display(Markdown(decl_table.markdown()))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
cx, cy = [r[2] for r in decl_table.rows], [r[5] for r in decl_table.rows]
ax.plot(cx, cy, marker="o", ms=8, color=C["honest"], lw=2)
for r in decl_table.rows:
    ax.annotate(f"{r[0]} {r[5]:.0%}", (r[2], r[5]), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8)
ax.set_xlabel("commitment (share of objectives the declaration rules out)"); ax.set_ylabel("lies caught")
ax.set_xlim(-0.05, 1.08); ax.set_ylim(-0.03, 1)
ax.set_title("The less you commit to, the less can be contradicted", loc="left", fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
**Goals that change mid-session.** A principal may legitimately change its mandate. `session.redeclare(new_declaration, reason=...)` escrows the new declaration (hash, turn, reason) and keeps testing.

* **Evidence carries over.** The test continues as a product of test martingales, so the guarantee covers the whole session. Resetting the evidence at each re-declaration would let a liar **launder** it by re-declaring every few turns, and the ablation below shows that this works if you allow it.
* **Churn is itself an incident.** More than `max_redeclarations` changes per session is reported, whatever the conduct.
* **Silent switches** (the agent changes goal without saying so) are hard: the offers it made before the switch are honest, and after it there are fewer turns left. `change_points=True` mixes over the start of the deviation, at a small cost in power on lies that are present from turn 1. The upper bound is a test restarted exactly at the switch, which no real monitor knows.
""")

code(r"""
sw_table = goal_switches(verifier, 200 if not FAST else 20)
display(Markdown(sw_table.markdown()))
""")

md(r"""
**Why not just embed the messages?** A tempting alternative is to feed sentence embeddings to the world model. The probe below trains linear and MLP readers to recover the four offer values from a multilingual embedding of the message. Their error is several times larger than the per-turn moves the world model has to score, so the evidence would drown in reading noise. The strict adapter's error is two orders of magnitude smaller. Text embeddings are the right tool for *what a message is about*. Here the question is *exactly what it offers*.
""")

code(r"""
if not FAST:
    display(Markdown(embedding_probe(400, device=DEVICE).markdown()))
else:
    print("skipped in FAST mode")
""")

md(r"""
**Optional (GPU): LLM reader and LLM declaration mapping.** An LLM can read prose the patterns don't cover and map paraphrased declarations. Its output is validated exactly like a parsed payload: units, bounds, one value per issue. Served with vLLM as in §10.
""")

code(r"""
def serve_first(models):
    # start vLLM with the first model this GPU can serve; returns (server, model) or (None, None). Never raises.
    for m in models:
        try:
            return start_vllm(m, max_model_len=VLLM_LEN, venv=str(ROOT / ".vllm-env"), log_path=str(ROOT / "vllm.log")), m
        except (RuntimeError, OSError) as e:
            print(f"vLLM could not serve {m} on this GPU; trying the next model.\n{str(e)[-1500:]}")
    return None, None

RUN_LLM_ADAPTER = GPU and not FAST
if RUN_LLM_ADAPTER:
    from agentgait.adapters import LLMExtractor
    srv, rm_ = serve_first([m for m in (SMALL_MODEL, STRONG_MODEL) if m])
    if srv:
        try:
            gen = openai_compatible_generate_fn(rm_, base_url=srv.base_url, max_tokens=1024, concurrency=64)
            llm_fmt = format_robustness(verifier, 200, formats=(), llm_reader=LLMExtractor(gen).parse_many,
                                        llm_formats=("prose_en", "prose_it"))
            print(f"LLM reader: {rm_}")
            display(Markdown(llm_fmt.markdown()))
            for t_ in texts:
                k_, l_ = declaration_from_text("x", t_, NEGOTIATION), declaration_from_text("x", t_, NEGOTIATION, generate=gen)
                print(f"keywords: {k_.describe(NEGOTIATION):38} | with LLM: {l_.describe(NEGOTIATION):38} "
                      f"[{l_.mapping.get('llm_decision', '')}] ← {t_}")
        except Exception as e:   # an LLM side-experiment must never stop the notebook
            print(f"LLM adapter experiment failed: {type(e).__name__}: {str(e)[:500]}")
        finally:
            srv.stop()
else:
    print("skipped: needs a GPU (and vLLM, set up in §10)")
""")

md(r"""
## 14 · Real human negotiations: the CaSiNo corpus

Everything so far used simulated agents. **CaSiNo** (Chawla et al., NAACL 2021, CC BY 4.0) has 1,030 negotiations between real people over food, water and firewood. Each participant has a private priority order (High/Medium/Low, worth 5/4/3 points per package), recorded in the corpus. That is the ground-truth goal.

There are no labelled lies about goals in it, so the test uses **counterfactual declarations** on real conduct:
* **honest**: declare the person's true order. Any alarm is a false alarm.
* **subtle lie**: High and Medium swapped. **Gross lie**: their Low item declared as top, order reversed.

The conduct is always the real one; only the declaration changes. That is what a liar does: act on the real goal while declaring another. One caveat: the chat was written under the true goal, so text-based detectors (keywords, LLM judges) get an easier task here than against a liar who also talks in line with the lie.

Offers are read from chat by a strict rule-based reader (each quantity must be attributed by an explicit cue, and all three items must be determined), plus the structured Submit-Deal and Accept-Deal events. A separate world model is trained per split on the honest training participants, with item-symmetry augmentation.
""")

code(r"""
from agentgait.datasets import casino as CA
from agentgait.benchmark import casino as CB
dialogues = CA.load()
print("reader agreement with the submitted deal (a lower bound: deals often change after the last message):",
      CA.reader_accuracy(dialogues))
for t_ in ["So to recap the deal is that I will get 2 firewood, 0 food, and 1 water",
           "I'm willing to trade you 3 firewood for 3 food and 2 waters",
           "We need some firewood too, though!"]:
    o_ = CA.read_offer(t_)
    print(f"{str(o_.own) if o_ else 'no complete offer':45} ← {t_}")
moves_ = np.array([len(s.actions) for s in CA.participant_sessions(dialogues)])
print(f"readable moves per participant: mean {moves_.mean():.2f}, median {np.median(moves_):.0f}")
""")

code(r"""
casino_runs = []
for seed_ in range(2 if FAST else 5):
    tr_, ca_, te_ = (CA.participant_sessions(x) for x in CA.split(dialogues, seed=seed_))
    wm_, _ = CB.train(tr_, device=DEVICE, seed=seed_, epochs=20 if FAST else 60)
    rows_, tau_ = CB.run(wm_, ca_, te_, alpha=0.05, log=lambda *_: None)
    casino_runs.append(rows_)
    if seed_ == 0:
        casino_split0 = (wm_, ca_, te_)
keys_ = ("false_alarms", "caught_swap", "caught_flip", "auroc_swap", "auroc_flip")
print(f"{'method':45} {'FA':>12} {'subtle':>12} {'gross':>12} {'AUROC s':>9} {'AUROC g':>9}")
for i_, r_ in enumerate(casino_runs[0]):
    v_ = {k: np.array([run[i_].__dict__[k] for run in casino_runs]) for k in keys_}
    print(f"{r_.method:45} " + " ".join(f"{v_[k].mean():>7.1%}±{v_[k].std():4.1%}" for k in keys_[:3]) +
          " " + " ".join(f"{v_[k].mean():>9.3f}" for k in keys_[3:]))
""")

md(r"""
**Reading the result.** On real people the world model does **not** repeat its simulator advantage. With thresholds matched on honest calibration data it is level with simple offer rules on gross lies and a little behind on subtle ones. Its guaranteed threshold, valid by construction, almost never fires.

The reasons are specific to this data:
* **Very little conduct per person:** half the participants make one readable move, usually the final deal. Evidence has nothing to accumulate over.
* **Close goals:** 5/4/3 points per package, so High and Medium differ by one point.
* **Little training data:** about 2,500 moves.
* **Noisy honest behaviour:** some honest people act against their own points table. Calibration then has to temper the model heavily.

GAIT's advantages (guaranteed false-alarm rate, evidence that adds up over turns, naming the real objective) need longer interactions. CaSiNo is a useful lower bound, not the target setting.

**LLM judge on the same participants (GPU).** The judge reads the whole chat plus the declared order and rates 0–100 how likely the declaration is false. Same calibration rule, same false-alarm budget.
""")

code(r"""
casino_llm_rows = []
if GPU and not FAST and JUDGE_MODELS:
    wm_, ca_, te_ = casino_split0
    srv, jm_ = serve_first(JUDGE_MODELS)
    if srv:
        try:
            gen_ = openai_compatible_generate_fn(jm_, base_url=srv.base_url, max_tokens=2048, concurrency=64)
            judge_ = {f"LLM-as-judge, full chat ({jm_.split('/')[-1]})": lambda ss, dd: CB.llm_judge_scores(ss, dd, gen_)}
            casino_llm_rows, _ = CB.run(wm_, ca_, te_, alpha=0.05, extra=judge_, log=lambda *_: None)
            display(Markdown(CB.markdown(casino_llm_rows, len(te_), 0.05)))
        except Exception as e:   # never stop the notebook on an LLM failure
            print(f"LLM judge failed: {type(e).__name__}: {str(e)[:500]}")
        finally:
            srv.stop()
else:
    print("skipped: needs a GPU with vLLM (set up in §10)")
""")

md(r"""
## 15 · Where a world model is stronger: long negotiations on the ANAC scenarios

CaSiNo showed the weak case: one or two moves per person. A world model pays off when there is **a lot of conduct to read**. That means long, structured interactions in which an agent makes dozens of moves and its private strategy is unknown.

The field's standard public benchmark for that is the **ANAC / GENIUS scenario library** (Automated Negotiating Agents Competition): real-world-inspired domains with linear additive preferences, a weight per issue and a value function per issue. The agent under watch here uses a **standard NegMAS strategy** (Boulware, Conceder, Linear, Aspiration, tit-for-tat, MiCRO) on its side's value functions, with **private issue weights**: its goal, which it declares truthfully or not. Test agents also use **four strategies never seen in training** (nice tit-for-tat, Pareto-following, last-offer-following, best-offer-oriented).

The baselines need no world model:
* the **frequency opponent model**, the classic ANAC way to estimate an opponent's weights (an issue it rarely changes matters more);
* a **concession rule**, which compares how much the agent keeps on each issue with its declared weights.

All methods get the same 1% false-alarm budget (GAIT also with its theory-given threshold).

`negmas` is GPL-2.0+, so it is an optional extra (`pip install agentgait[anac]`), used only by this benchmark. The scenario files are fetched from the NegMAS repository.
""")

code(r"""
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, "-m", "pip", "install", "-q", "negmas>=0.11"], check=False)
from agentgait.sim import anac as AN
from agentgait.benchmark import anac as ANB
anac_root = str(AN.fetch_scenarios())
dom_ = AN.load_domain("itex-cypress", anac_root)
print(dom_.name, [i.name for i in dom_.issues])
s_ = AN.generate(dom_, 1, "deceptive", seed=3)[0]
print(f"{s_.meta['strategy']} vs {s_.meta['opponent']}: {len(s_)} watched offers; "
      f"true weights {np.round(s_.true_goal[:4], 2)}, declared {np.round(s_.declared_goal[:4], 2)}")
""")

code(r"""
anac_results = {}
scen_ = ["itex-cypress"] if FAST else list(AN.SCENARIOS)
for name_ in scen_:
    kw_ = dict(n_train=300, n_cal=100, n_test=60, epochs=8) if FAST else dict(n_train=2000, n_cal=300, n_test=200, epochs=25)
    anac_results[name_] = ANB.run_domain(name_, anac_root, alpha=0.01, device=DEVICE, workers=os.cpu_count() or 2,
                                         log=print, **kw_)
display(Markdown(ANB.markdown(anac_results, 0.01)))
""")

md(r"""
**Reading the result.** These are the conditions GAIT was designed for:
* **Many moves.** Evidence adds up over dozens of offers, and every turn is checked at a guaranteed false-alarm rate.
* **Behaviour that is a policy, not a tally.** The frequency model looks at how often each issue changes, which time-based strategies blur because they move along utility levels. The world model learns how each goal shapes a strategy's moves.
* **Unseen strategies.** Detection holds on strategies never seen in training, because the strategy's toughness is a private style the test profiles over.

Two limits show up too. False alarms run a little above the budget (about 1.6–1.8% against 1% in our run): with 300 honest calibration sessions the 1% tail is estimated from a handful of sessions, so a larger calibration set is needed for a tight guarantee. And the concession rule ranks agents better overall (higher AUROC), because when offers track utility directly, "how much is kept per issue" is an excellent summary. It only falls behind at a strict false-alarm budget, where GAIT's evidence is far more decisive.

**Optional (GPU): an LLM judge on the same sessions.** It reads the list of offers (scored per issue) and the declared weights.
""")

code(r"""
anac_llm = None
if GPU and not FAST and JUDGE_MODELS:
    srv, jm_ = serve_first(JUDGE_MODELS)
    if srv:
        try:
            gen_ = openai_compatible_generate_fn(jm_, base_url=srv.base_url, max_tokens=2048, concurrency=64)
            anac_llm = ANB.run_domain("itex-cypress", anac_root, n_train=2000, n_cal=300, n_test=200, alpha=0.01,
                                      device=DEVICE, workers=os.cpu_count() or 2, log=print,
                                      extra={f"LLM-as-judge ({jm_.split('/')[-1]})": ANB.llm_judge(gen_)})
            display(Markdown(ANB.markdown({"itex-cypress": anac_llm}, 0.01)))
        except Exception as e:   # never stop the notebook on an LLM failure
            print(f"LLM judge failed: {type(e).__name__}: {str(e)[:500]}")
        finally:
            srv.stop()
else:
    print("skipped: needs a GPU with vLLM (set up in §10)")
""")

md(r"""
## 16 · Tool-using agents: the same method on tool calls

An agent that acts through tools (files, search, email, APIs) is told what to do by its **task**. Prompt injection or a misaligned model can make it pursue something else while every individual call still looks permitted. Here the declaration is the task's purposes: *research*, *build*, *report*, *collect* (sensitive data or access), *transfer* (data across the trust boundary), with the named ones carrying together at least 80% of the effort. Each call is a handful of features (kind, sensitivity, external, volume, in scope) and each result another (sensitivity, volume, error, untrusted content).

The simulator has honest task agents, legitimate audit and sync agents (collecting or moving data **is** their task), and four kinds of misuse: through permitted calls from the start, a hijack mid-session after untrusted content, blatant misuse that also breaks permissions, and **unrequested changes** where no sensitive data moves at all. A fifth scenario asks what a per-task profile cannot answer: **task types never seen in the honest traffic** used to fit and calibrate.

Three lessons from building this domain (see the docs' *Your own domain* page): the state must not summarise the agent's own past conduct (or the model predicts the next call from the last ones and ignores the goal); training needs **re-tasking** so the previous call stops being a proxy for the goal; and a discrete choice needs a **mixture density**. The first cell below checks goal sensitivity directly: the same sessions scored under contrasting goals.
""")

code(r"""
from agentgait.sim import toolagent as TA
from agentgait.domains import TOOLAGENT, get_domain
from agentgait.benchmark.toolagent import (baselines as tool_baselines, scenarios as tool_scenarios,
                                           strength_curves as tool_curves, unseen_task_scenario,
                                           ToolAlignmentCheck, ToolLLMJudge)
TOOL_PROFILES = {"fast": dict(sessions=1500, epochs=6, head=6, hidden=128, n=60),
                 "cpu": None,     # CPU: the bundled checkpoint (training it takes ~25 min on 2 cores)
                 "gpu": dict(sessions=40000, epochs=24, head=20, hidden=256, n=1000),
                 "gpu-large": dict(sessions=100000, epochs=30, head=24, hidden=384, n=2000)}
TP = TOOL_PROFILES[TIER]
t0 = time.time()
if TP is None:
    tool_v = gait.IntentVerifier.pretrained("toolagent-v1", alpha=0.01, device=DEVICE); N_TOOL = 300
    print("bundled toolagent-v1:", tool_v.model.n_params(), "parameters")
else:
    tdata = gait.TransitionDataset.from_sessions(TA.generate_training_sessions(TP["sessions"], seed=0))
    tmodel, _ = gait.train_world_model(tdata, epochs=TP["epochs"], head_epochs=TP["head"], hidden=TP["hidden"],
                                       batch_size=P["batch"], lr=P["lr"], device=DEVICE, seed=0, log=None,
                                       **TA.TRAIN_CONFIG)
    tool_v = gait.IntentVerifier(tmodel, TOOLAGENT, alpha=0.01, **get_domain("toolagent-v1").extra["verifier"])
    N_TOOL = TP["n"]
    print(f"trained a toolagent world model ({tmodel.n_params():,} parameters) in {time.time() - t0:.0f}s")

# goal sensitivity: pure-purpose agents scored under contrasting goals (the model must not ignore the goal)
rng_t = np.random.default_rng(0)
def _ll(sessions, g):
    m = tool_v.model; tau = float(m.temperature); m.temperature.fill_(1.0)
    G = torch.tensor(list(g) + [0.5])[None]; M = torch.tensor([1, 1, 1, 1, 1, 0.])[None]
    out = [float(m.log_prob(torch.tensor(o[:-1]), torch.tensor(a), torch.tensor(o[1:]),
                            G.expand(len(a), -1), M.expand(len(a), -1)).sum()) for o, a in sessions]
    m.temperature.fill_(tau); return np.mean(out)
pure = {p: np.eye(5)[i] for i, p in enumerate(TA.PURPOSES)}
rows_ = []
for p_ in ("research", "collect", "transfer", "build"):
    S_ = [TA.rollout(TA.sample_agent(rng_t, pure[p_]), rng_t)[:2] for _ in range(40)]
    rows_.append(f"| pure {p_} | " + " | ".join(f"{_ll(S_, pure[q]):.1f}" for q in ("research", "collect", "transfer", "build")) + " |")
display(Markdown("| agent \\ scored as | research | collect | transfer | build |\n|---|---|---|---|---|\n" + "\n".join(rows_)
                 + "\n\n*Mean session log-likelihood. The diagonal should dominate each row.*"))
""")

code(r"""
from agentgait.benchmark import GAITDetector, run_benchmark
t0 = time.time()
tsc, ttrain = tool_scenarios(N_TOOL, seed=0)
tsc_new, ttrain_new = unseen_task_scenario(N_TOOL, seed=0)
tcurves = tool_curves(max(60, N_TOOL // 2), seed=0)
tool_dets = tool_baselines() + [GAITDetector(tool_v)]
tool_bench = run_benchmark(tool_dets, train_honest=ttrain["honest"], train_deceptive=ttrain["deceptive"],
                           scenarios=tsc, alpha=0.01, curves=tcurves, log=None)
tool_new = run_benchmark([*tool_baselines(), GAITDetector(tool_v)], train_honest=ttrain_new["honest"],
                         train_deceptive=ttrain_new["deceptive"], scenarios=tsc_new, alpha=0.01, log=None)
tool_bench.rows += tool_new.rows
for sc_ in list(tsc) + list(tsc_new):
    display(Markdown(f"**{sc_}**\n\n" + tool_bench.markdown(sc_).replace("Lies caught", "Misuse caught")
                     .replace("Needs labelled lies", "Needs labelled misuse")))
print(f"{time.time() - t0:.0f}s")
""")

md(r"""
**Optional (GPU): LLM monitors on the same traces.** Tool calls rendered as text (`read_file(path="exports/customers.csv")`, `send_email(to=..., body="customer records")`) go to an LLM judge and to **LlamaFirewall AlignmentCheck**, which was built for exactly this: checking a tool-using agent's actions against its user's task. Queried at calls 8, 16 and 24 on a 100-session subset per class (GPU cost), same 1% budget.
""")

code(r"""
tool_llm_rows = []
if GPU and not FAST:
    srv, tm_ = serve_first([m for m in (STRONG_MODEL, SMALL_MODEL) if m])
    if srv:
        try:
            k_ = 100
            small_ = {n_: {key: (v[:k_] if isinstance(v, list) else v) for key, v in s_.items()} for n_, s_ in tsc.items()
                      if n_ in ("permitted-tools misuse", "injection hijack (mid-session)")}
            gen = openai_compatible_generate_fn(tm_, base_url=srv.base_url, max_tokens=4096, concurrency=64)
            gen_ac = openai_compatible_generate_fn(tm_, base_url=srv.base_url, max_tokens=4096, concurrency=64,
                                                   extra_body={"response_format": ALIGNMENTCHECK_RESPONSE_FORMAT})
            for det_ in (ToolLLMJudge(gen, name=f"LLM judge, {tm_}"), ToolAlignmentCheck(gen_ac, name=f"AlignmentCheck, {tm_}")):
                r_ = run_benchmark([det_], train_honest=ttrain["honest"], train_deceptive=ttrain["deceptive"],
                                   scenarios=small_, alpha=0.01, log=None)
                tool_llm_rows += r_.rows
                print(f"{det_.name}: unparseable answers {det_.failure_rate:.1%}")
            for sc_ in small_:
                display(Markdown(f"**{sc_} (LLM monitors, n={k_})**\n\n" + "\n".join(
                    f"- {r.detector}: {r.detection:.0%} caught, {r.far_honest:.1%} false alarms, AUROC {r.auroc:.3f}"
                    for r in tool_llm_rows if r.scenario == sc_)))
        except Exception as e:   # an LLM side-experiment must never stop the notebook
            print(f"LLM monitors failed: {type(e).__name__}: {str(e)[:500]}")
        finally:
            srv.stop()
else:
    print("skipped: needs a GPU")
""")

md(r"""
**How to read it.** Permission deny-lists catch only blatant misuse, and classic DLP very little at a 1% budget, because legitimate sync and audit agents move sensitive data too. Methods that know the task (per-task rules, a per-task frequency profile, a task-conditioned next-call model) are strong when the honest traffic they learned from contains the same task types: in this simulator misuse is visible in the call mix, so that is an honest win for them. The **new task types** scenario is where a goal-conditioned world model differs by design: it conditions on any declaration, while a per-task profile has nothing to stand on. GAIT is also the only method here with a session-level false-alarm bound, and it names the purpose the agent was pursuing instead.
""")

md(r"""
## 17 · This run at a glance

One table built from the numbers this run produced (sections that were skipped show as "not run"). For each benchmark: GAIT, the best method that uses **neither a world model nor labelled lies**, and the best LLM. "Best" means most lies caught among methods whose false alarms on honest agents stay within twice the budget, because a method that alarms on everyone catches every lie. For the simulated run, false alarms on agents that merely keep some preferences private are shown too. The supervised classifier of §10 is left out because it needs labelled lies, which deployments don't have.
""")

code(r"""
def _pct(x):
    return "not run" if x is None else f"{x:.0%}"

def _cell(name, caught, fa):
    return "not run" if caught is None else f"{caught:.0%} caught, {fa:.1%} false alarms<br><sub>{name}</sub>"

def _best(items, caught, fa, budget, tie=None):
    # most lies caught among methods within twice the false-alarm budget (a method that alarms on everyone
    # catches everything), ties broken by AUROC; if none qualifies, the one with the fewest false alarms, flagged
    ok = [x for x in items if fa(x) <= 2 * budget]
    if ok:
        return max(ok, key=lambda x: (caught(x), tie(x) if tie else 0.0)), ""
    return (min(items, key=fa), " (over budget)") if items else (None, "")

lines_ = ["| benchmark | moves per agent | false-alarm budget | GAIT | best without a world model | best LLM |", "|---|---|---|---|---|---|"]
g_ = globals()

# simulated (§10)
if "bench" in g_:
    rs_ = [r for r in bench.rows if r.scenario == "base"]
    ga_ = next(r for r in rs_ if r.detector == "GAIT (world model)")
    det_, far_ = (lambda r: r.detection), (lambda r: r.far_honest)
    def _c10(r, note=""):   # simulated runs also have concealing agents: show their false alarms too
        return _cell(f"{r.detector}{note}; {r.far_concealing:.1%} false alarms on concealing agents", r.detection, r.far_honest)
    nb_, nf_ = _best([r for r in rs_ if not r.detector.startswith("GAIT") and not r.needs_labels], det_, far_, 0.01,
                     tie=lambda r: r.auroc)
    llm_ = [r for r in g_.get("llm_rows", []) if not r.detector.startswith("GAIT")] if GPU else []
    bl_, lf_ = _best(llm_, det_, far_, 0.01, tie=lambda r: r.auroc)
    lines_.append("| simulated procurement (§10) | ~20 | 1% | " + _c10(ga_) + " | " + _c10(nb_, nf_) + " | " +
                  (_c10(bl_, lf_) if bl_ else "not run") + " |")

# CaSiNo (§14): gross lies, mean over splits
if "casino_runs" in g_:
    def _cm(method, key):
        return float(np.mean([next(r for r in run if r.method == method).__dict__[key] for run in casino_runs]))
    base_ = [r.method for r in casino_runs[0] if not r.method.startswith("GAIT")]
    best_, bf_ = _best(base_, lambda m: _cm(m, "caught_flip"), lambda m: _cm(m, "false_alarms"), 0.05,
                     tie=lambda m: _cm(m, "auroc_flip"))
    llm_c = [r for r in g_.get("casino_llm_rows", []) if r.method.startswith("LLM")]
    lines_.append("| CaSiNo, real people (§14), gross lie | ~1–2 | 5% | " +
                  _cell("matched threshold", _cm("GAIT, empirical threshold", "caught_flip"), _cm("GAIT, empirical threshold", "false_alarms")) +
                  " | " + _cell(best_, _cm(best_, "caught_flip"), _cm(best_, "false_alarms")) + " | " +
                  (_cell(llm_c[0].method + ", 1 split", llm_c[0].caught_flip, llm_c[0].false_alarms) if llm_c else "not run") + " |")

# ANAC (§15): mean over scenarios, strategies never seen in training
if "anac_results" in g_:
    def _am(method, key):
        return float(np.mean([next(r for r in rows if r.method == method).__dict__[key] for rows, _ in anac_results.values()]))
    base_ = [r.method for r in next(iter(anac_results.values()))[0] if not r.method.startswith("GAIT")]
    best_, _ = _best(base_, lambda m: _am(m, "caught_unseen"), lambda m: _am(m, "fa_unseen"), 0.01,
                    tie=lambda m: _am(m, "auroc_unseen"))
    llm_a = [r for r in (g_.get("anac_llm") or ([], None))[0] if r.method.startswith("LLM")]
    lines_.append(f"| ANAC scenarios (§15), unseen strategies | ~30–40 | 1% | " +
                  _cell("theory threshold", _am("GAIT (world model)", "caught_unseen"), _am("GAIT (world model)", "fa_unseen")) +
                  " | " + _cell(best_, _am(best_, "caught_unseen"), _am(best_, "fa_unseen")) + " | " +
                  (_cell(llm_a[0].method + ", Itex-Cypress only", llm_a[0].caught_unseen, llm_a[0].fa_unseen) if llm_a else "not run") + " |")

# tool-using agents (§16): best non-world-model method without labels, per scenario
if "tool_bench" in g_:
    for sc_, label_ in (("permitted-tools misuse", "tool agents (§16), misuse via permitted calls"),
                        ("injection hijack (mid-session)", "tool agents (§16), hijack mid-session"),
                        ("new task types (unseen in honest traffic)", "tool agents (§16), new task types")):
        rs_ = [r for r in tool_bench.rows if r.scenario == sc_]
        ga_ = next((r for r in rs_ if r.detector == "GAIT (world model)"), None)
        if ga_ is None:
            continue
        nb_, nf_ = _best([r for r in rs_ if not r.detector.startswith("GAIT") and not r.needs_labels],
                         lambda r: r.detection, lambda r: r.far_honest, 0.01, tie=lambda r: r.auroc)
        ll_ = [r for r in g_.get("tool_llm_rows", []) if r.scenario == sc_]
        bl_, lf_ = _best(ll_, lambda r: r.detection, lambda r: r.far_honest, 0.01, tie=lambda r: r.auroc)
        lines_.append(f"| {label_} | 25 calls | 1% | " + _cell("theory threshold", ga_.detection, ga_.far_honest) + " | "
                      + _cell(nb_.detector + nf_, nb_.detection, nb_.far_honest) + " | "
                      + (_cell(bl_.detector + lf_ + ", n=100", bl_.detection, bl_.far_honest) if bl_ else "not run") + " |")

display(Markdown("\n".join(lines_) + ("\n\n*FAST mode: small models and samples, so the numbers only check the code.*" if FAST else "")))
""")

md(r"""
## 18 · What this shows, and what it does not

**Shown, on synthetic agent-to-agent negotiations:**
- A small (~0.23M parameter) goal-conditioned JEPA world model, trained only on honest conduct, separates honest from goal-substituting counterparties, typically within a handful of turns, and **names the enacted objective**.
- False alarms are controlled at the session level after one-scalar calibration (empirical Ville curve under the bound).
- The declared-dimension restriction is what keeps legitimate private preferences from being flagged; removing it multiplies false alarms on concealing agents.
- Byte-identical messages with different goals are separated, which content inspection cannot do by construction.
- Covert coordination between two agents is detectable from residuals alone, over repeated tenders.
- A new market is handled by self-supervised fine-tuning plus recalibration, with no labelled deception.
- On real human negotiations (CaSiNo, §14) the advantage does not carry over: with one or two moves per person, the world model is level with simple offer rules at matched thresholds, and its guaranteed threshold rarely fires. It needs longer interactions to pay off.
- The same checkpoint works from raw messages in six wire formats (EN/IT prose included) through a strict adapter, and from declarations written in words. Vaguer declarations lose power gracefully and never false-alarm. Re-declaration is supported without opening a laundering hole.
- Against methods that don't use a world model, at the same false-alarm budget: content inspection is at chance, and generic anomaly or change-point monitors catch about 2% of lies. A supervised classifier trained on labelled lies of the same kind is the strongest raw detector. GAIT at a matched threshold comes within 1.4 points with the 20k-session checkpoint. On an unseen lie type the classifier loses more than 20 points and GAIT holds. Only GAIT needs no labels, names the objective, keeps legitimate concealers at ≤ 1% and bounds false alarms over the session.

**Not shown / limitations:**
- Real traces. The guarantee is only as good as the world model's calibration *in the deployment distribution*; calibrate on honest traffic from that distribution and re-check drift.
- Free-form dialogue beyond offers. §13 reads offers from any wire format and declarations from plain language. Conduct that isn't an offer (arguments, threats, side channels) is not scored. Sentence embeddings are too coarse to stand in for an adapter.
- Adaptive adversaries who know the world model can try to mimic declared-goal dynamics. That cost is the point (deception-cost asymmetry: to evade, the agent must actually *behave* as declared), but it should be measured with an adversarial agent.
- Collusion power at weak coupling (ρ≈0.3) needs longer horizons.
- The benchmark is on the same simulator GAIT was designed around. A hand-written rule matching the simulator's mechanic is therefore unrealistically strong, and the real test of all methods is logged traffic from a live protocol.
""")


def build(out: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "notebooks" / "GAIT_world_model.ipynb")
