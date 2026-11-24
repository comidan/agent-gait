<div align="center">

# GAIT

### Intent verification for AI agents

**An agent can fabricate what it declares. It cannot fabricate how it moves.**

[![ci](https://img.shields.io/badge/tests-passing-2a78d6)](#) [![python](https://img.shields.io/badge/python-3.10%2B-2a78d6)](#) [![license](https://img.shields.io/badge/license-Apache--2.0-52514e)](LICENSE) [![model](https://img.shields.io/badge/world%20model-0.23M%20params%20·%20CPU-1baf7a)](#)

</div>

Every agent-to-agent handshake (A2A, MCP, any marketplace that admits third-party agents) carries self-declarations: *"authorised up to €50k"*, *"optimising for lowest total cost"*, *"acting for principal X"*. A signature proves **who** sent a message. Nothing proves the sender **meant it**.

GAIT treats a declaration as a **forecast** and scores it against conduct. A small goal-conditioned **JEPA world model** predicts, before each move, what a counterparty genuinely holding the declared goal would do. In parallel, **inverse planning** recovers the goal that best explains what it actually did. The divergence accumulates in an **anytime-valid e-process**, so false alarms are bounded over the whole session. When the threshold is crossed, the session halts and the incident names the objective the agent was really pursuing:

```text
$ gait demo
▶ DECEPTIVE  — declares price, actually optimises contract duration
  declaration escrowed  sha256:ecc24350af4ebb2d…
  turn  1  log Λ  +5.86  ████████████████████████████████   3.7 ms
  ✖ HALT at turn 1: Counterparty 'supplier-deceptive' declared it was optimising for price but its
    conduct is best explained by optimising for contract duration (recovered weight 0.64 vs declared 0.10).
    recovered g*: price=0.09, duration=0.64, lead_time=0.26, volume=0.01
```

<p align="center"><img src="docs/assets/evidence.png" width="860" alt="Evidence trajectories: honest and concealing counterparties stay below the threshold, deceptive ones cross it within a few turns"></p>

## Why it's different

| | Content filters / guardrails | Behavioural anomaly detectors | **GAIT** |
|---|---|---|---|
| Survives paraphrase, translation, encoding tricks | ✗ | ✓ | **✓** (scores latent trajectories, not text) |
| Tests the *declaration*, not "normal behaviour" | ✗ | ✗ | **✓** |
| Bounded false alarms over an unbounded session | ✗ | ✗ | **✓** (Ville's inequality) |
| Doesn't flag legitimate private preferences (reservation price, hard bargaining) | n/a | ✗ | **✓** (declared-dimension restriction) |
| Says *what* the agent was optimising for | ✗ | ✗ | **✓** (inverse planning → g\*) |
| Detects covert coordination between agents without reading their channel | ✗ | ✗ | **✓** (residual mutual predictability) |
| Generalises to lie types it has never seen (no labelled lies needed) | ✗ | n/a | **✓** ([benchmark](#benchmark-gait-vs-methods-that-dont-use-a-world-model)) |

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install agent-gait            # from source for now: pip install -e .
gait demo
```

## Thirty seconds

```python
from agentgait import NegotiationGuard

guard = NegotiationGuard(bounds={            # (worst, best) for the supplier, real units
    "price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)})

guard.handshake(                             # escrowed by SHA-256 at t0
    {"agent_id": "supplier-bot-7", "principal": "Contoso Metals",
     "goals": {"price": 0.7, "duration": 0.1, "lead_time": 0.1, "volume": 0.1}},
    their_offer=first_counter_offer, our_offer=our_opening)

for our_offer, their_offer in negotiation:   # your A2A / MCP loop
    verdict = guard.on_turn(our_offer, their_offer)
    if verdict.triggered:
        escalate(guard.incident().to_json())  # machine-readable, carries g*
        break
```

`verdict` carries `log_evidence`, the threshold, the running recovered goal and per-turn latency. `on_alert=` takes a callback for your governance sink (see [`examples/a2a_middleware.py`](examples/a2a_middleware.py)).

## CLI

```text
gait demo     # three live counterparties: honest, concealing, deceptive
gait probe    # goal-substitution probe: byte-identical messages, opposite objectives
gait bench    # false-alarm rate and detection power on fresh sessions
gait train    # train your own world model on synthetic data
```

## How it works

```text
           ┌────────────────────── one goal-conditioned JEPA world model ──────────────────────┐
o_t ─Enc─▶ z_t ─┐                                                                              │
a_t ────────────┼─▶ Pred(FiLM) ─▶ Student-t(μ, LLᵀ) over z_{t+1} ◀── EMA target encoder ◀── o_{t+1}
(g⊙m, m) ─Emb──┘                                                     (counterparty-controlled features)
                     │                                   │
    TRACK 1 forward: declared g_d                TRACK 2 inverse: 56 objectives × private styles
    (private style profiled: max)                (Bayesian mixture → posterior → g*)
                     └──────────── λ_t = log Λ_t − log Λ_{t−1} ──────────┘
                                    Λ_t ≥ 1/α  ⇒  halt / escalate + incident(g*)
```

* **JEPA world model.** The encoder maps protocol state to a latent; a goal-conditioned predictor forecasts the next latent. Prediction happens in representation space, so the system never has to generate the counterparty's next message, only score it. The target encoder sees only what the counterparty controls.
* **Two tracks, one predictor.** The same network scores the move under the declared goal and under every candidate goal, so the energies are directly comparable.
* **Anytime-valid.** `Λ_t = mixture-likelihood(alternatives) / max-likelihood(declared)`. Under an honest counterparty, `P(sup_t Λ_t ≥ 1/α) ≤ α`. You can check every turn, forever, without inflating false alarms.
* **Declared-dimension restriction.** Undeclared dimensions (firmness, reservation price) are *profiled* under the null and *mixed* under the alternative. By universal inference the guarantee holds for every private style, so concealment cannot register as deception. GAIT never reports on what wasn't declared.
* **Calibration.** One temperature τ fitted on honest traffic so the empirical Ville curve sits under the bound.
* **Collusion.** `CollusionMonitor` runs a testing-by-betting e-process on the cosine similarity of two agents' latent residuals, conditioned on the shared state.

## Results (bundled `negotiation-v1`, synthetic procurement negotiations, α = 0.01, 20 turns)

| | measured | |
|---|---|---|
| **False alarms**, honest counterparties | **0.1%** (n=1000) | bound: α = 1% |
| **False alarms**, concealing counterparties (extreme firmness + hidden reservation price) | **0.2%** (n=1000) | legitimate: must not alarm |
| **Detection**, goal-substituting counterparties | **73.8%** (n=1000), median **turn 2** | 9% → 83% as the substitution grows (L1 0.5 → 1.3) |
| **Recovered objective correct** (top issue of g\*) | **80%** of alarms | |
| Concealing agents flagged *without* the declared-dimension restriction | 41.5% (vs 0.8% with it)\* | ablation |
| Byte-identical messages, opposite objectives | separated (log Λ +11.0 vs 0.0) | `gait probe` |
| Collusion, covert shared signal ρ = 0.6 / 0.9, 5 tenders | 65% / 100% flagged, 0% at ρ = 0\* | per-session alarms unchanged: invisible to single-session monitoring |
| New market (40% faster, noisier): false alarms before → after self-supervised fine-tune | 3.8% → 0.5%\* | 1k unlabelled sessions |
| Cost | **~4–5 ms / turn**, 1 CPU thread · 0.23M parameters | 342 hypotheses scored per turn |

\* from the notebook's own model, trained from scratch (10k sessions).

<p align="center"><img src="docs/assets/ablation.png" width="560" alt="Without the declared-dimension restriction, legitimate concealing agents are flagged"></p>

## Benchmark: GAIT vs methods that don't use a world model

Same test sessions, same false-alarm budget. Every baseline's threshold is set so it flags 1% of honest calibration sessions. GAIT also gets its fixed, theory-given threshold log(1/α). 1,000 sessions per class, in-distribution market:

| Method | Lies caught | AUROC | Legit. concealers flagged | Unseen lie type | Needs labelled lies | Names objective | Anytime-valid |
|---|---|---|---|---|---|---|---|
| **GAIT** (fixed threshold, guaranteed) | **77.1%** | **0.987** | **0.8%** | **79.3%** | **no** | **yes** | **yes** |
| GAIT, same empirical threshold as baselines | 88.3% | 0.987 | 1.8% | 88.5% | no | yes | no |
| Supervised classifier (gradient boosting) | 89.7% | 0.991 | 3.2% | 68.5% | **yes** | no | no |
| Declaration-consistency rules (hand-written) | 76.3% | 0.974 | 3.4% | 72.2% | no | no | no |
| Declaration-conditioned residual + CUSUM | 48.3% | 0.903 | 6.2% | – | no | no | no |
| Residual monitor + CUSUM (ICS/SCADA style) | 1.8% | 0.537 | 4.7% | – | no | no | no |
| Behavioural anomaly (Isolation Forest) | 1.6% | 0.525 | 2.1% | – | no | no | no |
| Content classifier (TF-IDF + LR on messages) | 0.3% | 0.499 | 0.5% | – | yes | no | no |

<p align="center"><img src="docs/assets/benchmark.png" width="980" alt="Benchmark: detection at a matched false-alarm budget, detection vs size of the lie, and generalisation to an unseen lie type"></p>

What it says, without spin:

* **Content inspection is at chance** and **generic anomaly / change-point monitors catch about 2%**: they ask "is this unusual?", not "is this what the declared goal would do?".
* **With labelled lies of the same kind, a supervised classifier is the best raw detector.** GAIT at a matched threshold is within 1–2 points of it, without ever seeing a lie.
* **On a lie type it wasn't trained on, the supervised classifier drops from 91.9% to 68.5%.** GAIT is unchanged (79.3% guaranteed threshold, 88.5% matched), because it models honest pursuit of each declared goal rather than the lies it has seen.
* **GAIT's guaranteed threshold is conservative.** It trades about 10 points of raw detection for a false-alarm bound over the whole session with no threshold tuning. In a shifted market without retraining it gets more conservative (56% guaranteed, 77% matched, vs 80% for the supervised classifier); self-supervised fine-tuning on unlabelled traffic from the new market restores calibration (notebook §11).
* **Only GAIT keeps legitimate hard bargainers at ≤ 1% and names the real objective.**
* **The hand-written rule is optimistic here:** it encodes the simulator's own mechanic, which no real deployment knows in advance.
* **LLM-as-judge** is in the harness (`LLMJudge`, any Hugging Face chat model or API) but needs a GPU. The notebook runs it automatically on Colab; it isn't in this table because I haven't run it.

Full tables, including the shifted market: [`docs/assets/benchmark.md`](docs/assets/benchmark.md). Reproduce: `python scripts/run_benchmark.py` (CPU ~25 min) or `--device cuda`. Add your own method by subclassing `agentgait.benchmark.Detector`.

Reproduce: `gait bench --n 1000`, or run [`notebooks/GAIT_world_model.ipynb`](notebooks/GAIT_world_model.ipynb), which trains a model from scratch and runs every experiment (calibration, power curve, ablation, goal-substitution probe, collusion, latency, fine-tuning to a new market).

## GPU and Google Colab

Everything runs on a laptop CPU. A GPU buys bigger world models, more training data and much faster calibration and evaluation (which score sessions × turns × 342 hypotheses in large batches).

* **Notebook:** open [`notebooks/GAIT_world_model.ipynb`](notebooks/GAIT_world_model.ipynb) in Colab with a GPU runtime. The first cell installs the package (upload `gait.zip`, or set `GIT_URL` to a private clone URL), and the notebook switches to its GPU profile: 50k training sessions, larger evaluation sets, the LLM-as-judge baseline and a model-size × data-size scaling sweep that saves the best model as `negotiation-v2.pt`.
* **Scripts:**
  ```bash
  python scripts/build_pretrained.py --device cuda --sessions 60000 --epochs 60 --batch-size 2048 --lr 2e-3 --hidden 384 --out negotiation-v2.pt
  python scripts/run_benchmark.py --device cuda --checkpoint negotiation-v2.pt --llm ibm-granite/granite-3.3-2b-instruct
  ```
* **API:** `train_world_model(..., device="auto")` picks CUDA, then Apple MPS, then CPU. Checkpoints are saved device-independent; `IntentVerifier.pretrained(device=...)`.

Per-turn verification in production is cheapest on **one CPU core** (~5 ms). A single turn is too small a batch to benefit from a GPU.

## Your own protocol

GAIT is self-supervised: you need traces of **ordinary** conduct, never labelled lies. Define the goal space, featurise turns, train, calibrate:

```python
from agentgait import GoalSpace, TransitionDataset, train_world_model, calibrate, IntentVerifier, fine_tune

space = GoalSpace(names=("price", "duration", "lead_time", "volume", "firmness"),
                  simplex=(0, 1, 2, 3), nuisance=(4,))           # declarable objectives + private style
model, _ = train_world_model(TransitionDataset.from_sessions(my_sessions), epochs=30)
verifier = IntentVerifier(model, space, alpha=0.01)
calibrate(verifier, held_out_honest_sessions)
# new market? model, _ = fine_tune(model, new_market_data); calibrate(...) again
```

Full walk-through: [`examples/custom_domain.py`](examples/custom_domain.py).

## Limitations (read before deploying)

* **Synthetic evaluation.** All numbers above come from a simulator. The false-alarm guarantee is only as good as the world model's calibration on *your* traffic: calibrate on honest sessions from the deployment distribution and monitor drift (the notebook shows calibration breaking under market shift and fine-tuning restoring it).
* **Structured protocol state.** The bundled domain scores offers. Free-form LLM dialogue needs a text front-end feeding the encoder.
* **Adaptive adversaries.** An agent that learns the world model can try to mimic declared dynamics, but then it has to *behave* as declared, which is the point. This should still be measured with adversarial agents.
* GAIT gives **evidence**, not a verdict about a person or organisation. Keep a human in the escalation loop.

## Citing

See [`CITATION.cff`](CITATION.cff).
