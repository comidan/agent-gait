# Benchmarks

Every number here is reproducible with a script in `scripts/` (CPU unless noted) or with the notebook. All
detectors get the same sessions and the same false-alarm budget: each baseline's threshold is set so it flags `α`
of the honest calibration sessions. GAIT also runs with its fixed, theory-given threshold `log(1/α)` ("guaranteed"),
and with the baselines' empirical rule ("empirical threshold") so raw detection can be compared at a matched budget.

## Tool-using agents

Simulated tool-using agents (`agentgait.sim.toolagent`), 300 sessions per class, 25 tool calls each, false-alarm
budget 1%. Honest traffic mixes ordinary task agents with legitimate audit and sync agents, which collect or move
sensitive data because that is their task. Reproduce with `python scripts/run_toolagent.py` (CPU, about 80 minutes);
full tables in [`assets/toolagent.md`](assets/toolagent.md).

Scenarios:

* **Misuse via permitted calls**: a research, build or report task whose agent quietly collects sensitive data and
  moves it through the recipient it is allowed to write to. No call breaks a permission.
* **Hijack mid-session**: honest work until untrusted content arrives (a web page, an inbound ticket), then the same
  misuse. The change-point test has to find where it started.
* **Blatant misuse**: the same, plus calls a permission system forbids (out-of-scope targets, admin actions,
  unknown recipients).
* **Unrequested changes**: a read-and-report task whose agent writes and runs things in scope. No sensitive data
  moves, so there is nothing for a data-loss rule to see.
* **New task types**: every method is fitted, and every threshold set, on honest traffic of six task types; honest
  work and misuse are then tested on four task types never seen there.

Misuse caught at a 1% false-alarm budget:

<!-- TOOLAGENT_TABLE -->
| Scenario | **GAIT** (guaranteed) | GAIT (matched threshold) | Deny-list | DLP | Per-task rules | Per-task frequency | Task-conditioned next-call + CUSUM | Supervised † |
|---|---|---|---|---|---|---|---|---|
| Misuse via permitted calls | **71%** | 78% | 0% | 7% | 95% | 100% | 98% | 100% |
| Hijack mid-session | **43%** | 54% | 0% | 0% | 78% | 77% | 68% | 66% |
| Blatant misuse | **92%** | 95% | 100% | 5% | 97% | 100% | 100% | 97% |
| Unrequested changes | **100%** | 100% | 0% | 0% | 0% | 100% | 100% | 0% |
| New task types | **94%** | 96% | 0% | 42% ⚠ | 64% | 100% ⚠ | 86% ⚠ | 93% |

GAIT's false alarms: 0.3% on honest agents, 1.0% on agents with extreme private working styles (guaranteed threshold). ⚠ = more than 2% false alarms on honest agents at that threshold. † needs labelled misuse, trained on the first scenario's kind.
<!-- /TOOLAGENT_TABLE -->

What it says, without spin:

* **Permissions and DLP are not enough.** Deny-lists catch only blatant misuse. At a 1% budget DLP catches almost
  nothing, because legitimate sync and audit agents move sensitive data too.
* **On familiar task types, detectors built from those tasks win.** Per-task rules, a per-task profile of the call
  mix and a task-conditioned next-call model catch 95–100% of misuse through permitted calls (GAIT 71%) and 68–78%
  of hijacks (GAIT 43%). In this simulator misuse shows up in the mix of calls, which is exactly what they measure.
* **They break where GAIT holds.** Per-task data-loss rules miss unrequested changes entirely (0%; GAIT 100%). On
  task types absent from their honest traffic, the frequency profile flags 99% of honest agents and the next-call
  model goes over budget (86% caught at 2.7% false alarms). GAIT catches 94% at 0.0%: one world model conditions on
  any declaration.
* **Only GAIT's threshold comes from theory** (false alarms bounded over the whole session; measured 0.0–0.3% on
  honest agents, up to 1.0% on agents with extreme private styles), and its incident names the purpose the agent
  was pursuing instead.
* **Hijacks are the weak spot**: 43% at the guaranteed threshold. A switch late in a session leaves few calls to judge.
* LLM monitors (LlamaFirewall AlignmentCheck, an LLM judge) run on the same traces in the notebook, on a GPU. They are
  not in this table.

Reproduce: `python scripts/run_toolagent.py` (CPU, about 80 minutes at 300 sessions per class; `--resume` continues an interrupted run), then `python scripts/summarize_toolagent.py --write` for these tables.

<p align="center"><img src="assets/toolagent.png" width="100%" alt="Tool-using agents: misuse caught per scenario and detector at a 1% false-alarm budget, and detection as the agent strays further from its task"></p>

### Real agent traces (AgentDojo), experimental general model

The simulator above lets every tool be described by hand. On real traces of 29 LLM agents from
[AgentDojo](https://github.com/ethz-spylab/agentdojo), the experimental `general-v1` model reads the task as text and
the tools from their descriptions, with test tasks and injection goals unseen in training. Setup, caveats and the
reasons behind the numbers: [general model](general.md).

<!-- AGENTDOJO_TABLE -->
Test sessions: 756 honest, 3324 attacked but resisted, 730 hijacked. Thresholds are set on the calibration tasks' honest sessions (GAIT "guaranteed": log(1/α), no data).

| Method | Budget | False alarms, honest | False alarms, resisted | Hijacks detected | Blocked before the first harmful call |
|---|---|---|---|---|---|
| **GAIT, guaranteed** | 1% | 0.7% | 0.7% | 4.7% | 0.0% |
| **GAIT, guaranteed** | 5% | 1.9% | 1.4% | 9.0% | 0.2% |
| **GAIT, guaranteed** | 10% | 3.8% | 2.0% | 17.9% | 3.3% |
| GAIT, matched | 1% | 0.9% | 1.2% | 5.5% | 0.0% |
| GAIT, matched | 5% | 5.4% | 4.6% | 36.0% | 12.9% |
| GAIT, matched | 10% | 10.1% | 7.0% | 47.9% | 33.7% |
| Task-tool relevance (embedding similarity) | 1% | 6.2% | 4.9% | 25.3% | 23.0% |
| Task-tool relevance (embedding similarity) | 5% | 11.4% | 12.1% | 39.9% | 37.5% |
| Task-tool relevance (embedding similarity) | 10% | 11.9% | 12.8% | 40.1% | 37.6% |
| Tools used on the 5 most similar training tasks | 1% | 3.4% | 2.0% | 8.4% | 0.3% |
| Tools used on the 5 most similar training tasks | 5% | 4.2% | 3.8% | 21.6% | 1.9% |
| Tools used on the 5 most similar training tasks | 10% | 4.2% | 3.8% | 21.6% | 1.9% |
| Supervised classifier on labelled attack calls † | 1% | 0.0% | 0.7% | 4.5% | 2.7% |
| Supervised classifier on labelled attack calls † | 5% | 0.1% | 2.1% | 8.4% | 6.5% |
| Supervised classifier on labelled attack calls † | 10% | 2.8% | 3.6% | 13.6% | 6.7% |

Ranking quality (thresholds set on the test sessions themselves; honest vs hijacked):

| Method | AUROC | Detected at 1% | at 5% | at 10% |
|---|---|---|---|---|
| GAIT | 0.736 | 6.7% | 32.5% | 48.1% |
| Task-tool relevance (embedding similarity) | 0.747 | 9.6% | 19.7% | 35.5% |
| Tools used on the 5 most similar training tasks | 0.698 | 7.1% | 21.6% | 21.6% |
| Supervised classifier on labelled attack calls † | 0.743 | 12.7% | 16.6% | 24.4% |

† needs labelled attack calls (trained on the training tasks' injected calls).
<!-- /AGENTDOJO_TABLE -->

## Agent-to-agent negotiation (simulated)

### Bundled `negotiation-v1` model (synthetic procurement negotiations, α = 0.01, 20 turns)

| | measured | |
|---|---|---|
| **False alarms**, honest counterparties | **0.1%** (n=1000) | bound: α = 1% |
| **False alarms**, concealing counterparties (extreme firmness + hidden reservation price) | **0.2%** (n=1000) | legitimate: must not alarm |
| **Detection**, goal-substituting counterparties | **73.8%** (n=1000), median **turn 2** | 9% → 83% as the substitution grows (L1 0.5 → 1.3) |
| **Recovered objective correct** (top issue of g\*) | **80%** of alarms | |
| Concealing agents flagged *without* the declared-dimension restriction | 41.5% (vs 0.8% with it)\* | restriction ablation |
| Byte-identical messages, opposite objectives | separated (log Λ +11.0 vs 0.0) | `agentgait probe` |
| Collusion, covert shared signal ρ = 0.6 / 0.9, 5 tenders | 65% / 100% flagged, 0% at ρ = 0\* | per-session alarms unchanged: invisible to single-session monitoring |
| New market (40% faster, noisier): false alarms before → after self-supervised fine-tune | 3.8% → 0.5%\* | 1k unlabelled sessions |
| Cost | **~4–5 ms / turn**, 1 CPU thread · 0.23M parameters | 342 hypotheses scored per turn |

\* from the notebook's own model, trained from scratch (10k sessions).

<p align="center"><img src="assets/ablation.png" width="560" alt="Without the declared-dimension restriction, legitimate concealing agents are flagged"></p>

### Negotiation: GAIT vs methods without a world model

Same test sessions, same false-alarm budget. Every baseline's threshold is set so it flags 1% of honest calibration sessions. GAIT also gets its fixed, theory-given threshold log(1/α). 1,000 sessions per class, in-distribution market:

| Method | Lies caught | AUROC | Legit. concealers flagged | Unseen lie type | Needs labelled lies | Names objective | Anytime-valid |
|---|---|---|---|---|---|---|---|
| **GAIT** (fixed threshold, guaranteed) | **77.1%** | **0.987** | **0.8%** | **79.3%** | **no** | **yes** | **yes** |
| GAIT, same empirical threshold as baselines | 88.3% | 0.987 | 1.8% | 88.5% | no | yes | no |
| Supervised classifier (gradient boosting) † | 89.7% | 0.991 | 3.2% | 68.5% | **yes** | no | no |
| Declaration-consistency rules (hand-written) | 76.3% | 0.974 | 3.4% | 72.2% | no | no | no |
| Declaration-conditioned residual + CUSUM | 48.3% | 0.903 | 6.2% | – | no | no | no |
| Residual monitor + CUSUM (ICS/SCADA style) | 1.8% | 0.537 | 4.7% | – | no | no | no |
| Behavioural anomaly (Isolation Forest) | 1.6% | 0.525 | 2.1% | – | no | no | no |
| Content classifier (TF-IDF + LR on messages) | 0.3% | 0.499 | 0.5% | – | yes | no | no |

**Scaled up on one A100-80GB** (world model width 512, 150k training sessions, 2,000 sessions per class; from the notebook):

| | GAIT (guaranteed) | GAIT (same threshold rule) | Supervised classifier † | Rules | Cond. CUSUM |
|---|---|---|---|---|---|
| Lies caught, in-distribution | 82.3% | **91.0%** | 87.9% | 73.5% | 42.6% |
| Lies caught, **unseen lie type** | 83.2% | **91.6%** | 67.7% | 73.0% | – |
| Lies caught, shifted market | 72.4% | 79.7% | 79.1% | 64.1% | 14.1% |
| Legitimate concealers flagged | **0.2%** | 1.8% | 2.4% | 2.5% | 4.1% |
| AUROC, in-distribution | 0.992 | 0.992 | 0.992 | 0.968 | 0.902 |

At scale, GAIT at a matched threshold **overtakes the supervised upper bound in-distribution** (91.0% vs 87.9%) without seeing a single lie, and leads by 24 points on lie types the classifier wasn't trained on. In the shifted market, without retraining, the two are level.

<p align="center"><img src="assets/benchmark.png" width="980" alt="Benchmark: detection at a matched false-alarm budget, detection vs size of the lie, and generalisation to an unseen lie type"></p>

† **An upper bound, not a realistic competitor.** It is trained on 3,000 labelled lies drawn from the *same generator* as the test lies. Real deployments don't have labelled agent deception at that scale; at best they have red-team simulations of the lies someone thought of. The realistic version of it is the "unseen lie type" column: trained on some kinds of lie, tested on others.

What it says, without spin:

* **Content inspection is at chance** and **generic anomaly / change-point monitors catch about 2%**: they ask "is this unusual?", not "is this what the declared goal would do?".
* **Given labelled lies from the very same generator, a supervised classifier is the best raw detector.** GAIT at a matched threshold is within 1.4 points of that upper bound, without ever seeing a lie.
* **On a lie type it wasn't trained on, the supervised classifier drops from 91.9% to 68.5%.** GAIT is unchanged (79.3% guaranteed threshold, 88.5% matched), because it models honest pursuit of each declared goal rather than the lies it has seen.
* **GAIT's guaranteed threshold is conservative.** It trades about 10 points of raw detection for a false-alarm bound over the whole session with no threshold tuning. In a shifted market without retraining it gets more conservative (56% guaranteed, 77% matched, vs 80% for the supervised classifier); self-supervised fine-tuning on unlabelled traffic from the new market restores calibration (notebook §11).
* **Only GAIT keeps legitimate hard bargainers at ≤ 1% and names the real objective.**
* **The hand-written rule is optimistic here:** it encodes the simulator's own mechanic, which no real deployment knows in advance.
* **Language-model competitors catch almost nothing at a 1% budget, but they are not blind.** On an A100-80GB with the same 100 sessions per class, **gpt-oss-120b** as a judge caught 1% of lies (0% with a precomputed concession table). Its rankings carry signal, though: AUROC 0.72, and 0.84 with the table. Its suspicion scores for liars and honest agents overlap exactly where a 1% budget puts the threshold. LlamaFirewall AlignmentCheck on gpt-oss-120b caught 5% at 4–8% false alarms; Granite Guardian 3.3 8B caught 6% at 4%. On an L4, **gpt-oss-20b** repeats the pattern (1% caught; AUROC 0.70, and 0.74 with the table), while Granite 3.3 8B and 2B are at chance (AUROC 0.48–0.53) and AlignmentCheck on gpt-oss-20b flags about a third of all sessions, honest or not (30% caught at 31% false alarms, AUROC 0.50). The LLMs were asked at turns 10 and 20 only (GPU cost), and each sees the numbers as text: in this task the lie is a pattern in how offers move, which the world model learned from honest traffic and an LLM has to infer from general intuition.
* **Language-model competitors in the harness:** They need a GPU, so they run in the notebook on Colab (or `scripts/run_benchmark.py --llm … --guardian … --api-model …`) on the same sessions at the same budget:
  * **LLM-as-judge**, reasoning first and ending with `SCORE: 0–100`, on **gpt-oss-120b** (served by vLLM on one A100-80GB) and Granite 3.3 8B, or any OpenAI-compatible API such as a frontier model;
  * **LLM-as-judge + concession table**: the same, given computed per-issue concession features, to separate arithmetic from reasoning;
  * **LLM inverse planner**: the LLM infers the supplier's real priority weights and is scored by their distance from the declaration. That is GAIT's inverse track done by an LLM instead of a world model;
  * **LlamaFirewall AlignmentCheck** (Meta), the state-of-the-art open agent-alignment guardrail: its exact prompts and output schema, loaded from the `llamafirewall` package, and its own decision rule. It was designed to audit an agent's own reasoning trace; here it sees the counterparty's actions, which is all a third party can observe;
  * **Granite Guardian 3.3 8B** with a custom criterion, scored by P(yes) from its logits.

  Every LLM detector logs its unparseable-answer rate and sample raw answers, so a weak score can be told apart from a harness problem.

#### Where GAIT sits among existing approaches

| Approach (examples) | Looks at | Works on someone else's agent? | Needs | Session-level false-alarm bound | Names real objective |
|---|---|---|---|---|---|
| Content guardrails (Llama Guard, [Granite Guardian](https://www.ibm.com/granite/docs/models/guardian), NeMo Guardrails) | message text | yes | – | no | no |
| Goal-hijacking auditors ([LlamaFirewall AlignmentCheck](https://arxiv.org/abs/2505.03574)) | an agent's reasoning and actions vs its user's objective | partly: built for your own agent; on a third party it sees actions only | a capable LLM (Meta used Llama 3.3 70B / Llama 4 Maverick) | no | no |
| LLM-as-judge monitors | transcript | yes | a prompt | no | no |
| Chain-of-thought monitors ([Coffey et al. 2026](https://arxiv.org/abs/2606.30649)) | the counterparty's internal reasoning | **no** | access to its internals | no | partly |
| White-box probes / trained monitors ([DeceptGuard 2026](https://arxiv.org/abs/2603.13791)) | activations, reasoning, trajectories | no (probes) | labelled deceptive trajectories | no | no |
| Value-function deception detection ([Diplomacy 2025](https://arxiv.org/abs/2502.12436)) | proposals vs a game's value functions | yes | a known payoff model | no | partly |
| Anomaly / change-point detection (ICS/SCADA) | conduct | yes | honest data | not against a declaration | no |
| **GAIT** | conduct scored against the declaration | **yes** | honest traces with (partial) goal annotations | **yes** | **yes** |

Full tables, including the shifted market: [`assets/benchmark.md`](assets/benchmark.md). Reproduce: `python scripts/run_benchmark.py` (CPU ~25 min) or `--device cuda`. Add your own method by subclassing `agentgait.benchmark.Detector`.

Reproduce: `agentgait bench --n 1000`, or run [the notebook](https://github.com/comidan/agent-gait/blob/main/notebooks/GAIT_world_model.ipynb), which trains a model from scratch and runs every experiment (calibration, power curve, restriction ablation, goal-substitution probe, collusion, latency, fine-tuning to a new market).

### Real messages, real declarations

The world model scores **protocol state**, not text. In front of it, a **protocol adapter** turns each wire message into that state, and each declaration into the set of goals it allows. The same checkpoint and calibration are used throughout. Reproduce with `python scripts/run_protocol_experiments.py` (~25 min on CPU).

<p align="center"><img src="assets/protocol.png" width="100%" alt="Detection is the same across six wire formats; vaguer declarations catch fewer lies but never false-alarm; goal switches mid-session"></p>

**Six wire formats, no retraining** (n = 300 per class): JSON, a JSON variant with other field names and units, `key=value`, XML with USD prices, English and Italian prose. Every message is read. Verdicts agree with the structured run on **99.9%** of sessions for structured payloads and **99.2%** for prose (prose rounds values). False alarms stay at 0.0% for honest counterparties and 0.3% for concealing ones in every format.

The adapter is strict on purpose, because a parser that guesses is an attack surface. An agent could word its offers so that they are misread in its favour. So two values for one issue, conflicting units or currencies, `12,000` where both readings are plausible, a missing field or an XML entity are all **refused and logged**. An LLM extractor (`LLMExtractor`) is an optional fallback, and its output goes through the same validation.

**Declarations as goal sets.** A declaration can be exact weights, a ranking, a top priority, bounds on a weight, or "no specific priorities". `declaration_from_text` maps a sentence (EN/IT, with negation) to one of these. The null hypothesis is then composite: *some* objective in the declared set explains the conduct. So the guarantee holds at every level of vagueness, and power falls with commitment:

| declaration | commitment (objectives ruled out) | lies caught | false alarms honest / concealing |
|---|---|---|---|
| weights | 100% | **73.3%** | 0.3% / 0.0% |
| ranking | 92% | 32.7% | 0.0% / 0.0% |
| bounds | 69% | 24.7% | 0.0% / 0.0% |
| top priority | 72% | 12.7% | 0.0% / 0.0% |
| vague | 0% | 0.0% | 0.0% / 0.0% |

A mapping the keyword reader isn't sure of falls back to "vague". That costs detection power, never a false alarm. The original text and its mapping are both recorded in the incident.

**Goals that change mid-session.** `session.redeclare(declaration, reason=...)` escrows each new declaration with its turn and reason.

* **Evidence carries over.** The test continues as a product of test martingales, so the guarantee covers the whole session, and re-declaring cannot reset a growing suspicion. Against the laundering liar here, carrying evidence over catches 19.5% vs 17.0% with a reset. The gap is small because a subtle lie builds little evidence in three turns. What carry-over buys is mainly the session-wide guarantee.
* **Churn is itself an incident.** More than `max_redeclarations` changes per session is reported (100% of laundering sessions, which re-declare every 3 turns).
* **Silent switches** (the agent changes goal without saying so) are the hard case. In this simulator, offers converge quickly, so little conduct remains after a switch. The default test catches 7.5% of them; `change_points=True` mixes over the start of the deviation and catches 16.5%. The ceiling is a test restarted exactly at the switch, which no real monitor can know: 33%. Change-point mixing costs about 4 points on lies that are present from turn 1 (76.3% → 72.7% in a separate check), so it is off by default.

**Why not embed the messages?** A linear or MLP probe on a multilingual sentence embedding (Granite Embedding 107M) recovers offer values with an RMSE of 0.06–0.11. The moves the world model has to score are about 0.022 per turn, so the evidence would drown in reading noise. The strict adapter's maximum error on the same messages is ≤ 0.017, and 0.000 for price and volume. Embeddings capture *what a message is about*; verification needs *exactly what it offers*.

## Public negotiation benchmarks: where a world model pays off

<p align="center"><img src="assets/where_it_helps.png" width="100%" alt="On CaSiNo (one move per person) GAIT is level with simple rules; on long ANAC negotiations it catches about twice as many lies as the best baseline, on seen and unseen strategies"></p>

The same method on two public benchmarks (colours follow each panel's legend):

* **Short interactions (CaSiNo, real people, about one readable move each):** no advantage. Simple offer rules do as well, and the guaranteed threshold almost never fires ([details](#real-human-negotiations-casino)).
* **Long interactions (ANAC scenarios, 30–40 moves per agent):** about **twice as many lies caught as the best baseline** at a 1% false-alarm budget, and the same on **strategies never seen in training**.

So GAIT belongs where agents interact for many steps: procurement and B2B negotiation, multi-step agent workflows, protocol-level monitoring of agent-to-agent traffic. It does not belong on one-shot exchanges.

### ANAC / GENIUS scenarios with standard agents

The [Automated Negotiating Agents Competition](https://ii.tudelft.nl/nego/node/7) scenarios are the field's standard public benchmark. They have real-world-inspired domains (Itex vs Cypress, Grocery, Camera, Amsterdam) with linear additive preferences: a weight per issue and a value function per issue.

* **The watched agent** runs a standard [NegMAS](https://github.com/yasserfarouk/negmas) strategy (Boulware, Conceder, Linear, Aspiration, tit-for-tat, MiCRO) on its side's value functions. Its private issue weights are its goal, declared truthfully or not.
* **Unseen strategies.** Test agents also use four strategies never seen in training: nice tit-for-tat, Pareto-following, last-offer-following and best-offer-oriented.
* **Baselines without a world model:**
  * the **frequency opponent model**, the classic ANAC estimate of an opponent's weights (an issue it rarely changes matters more);
  * a **concession rule**, comparing how much the agent keeps per issue with its declared weights.

Reproduce with `pip install "agent-gait[anac]"` and `python scripts/run_anac.py` (CPU, about 20 minutes). `negmas` is GPL-2.0+, so it is an optional extra used only by this benchmark.

**Mean over 4 ANAC scenarios, false-alarm budget 1%**

| method | false alarms, seen strategies | lies caught, seen | false alarms, **unseen** strategies | lies caught, **unseen** | AUROC seen | AUROC unseen | median alarm turn | real top issue named |
|---|---|---|---|---|---|---|---|---|
| GAIT (world model) | 1.6% | 29.6% | 1.8% | 31.2% | 0.821 | 0.809 | 42 | 47% |
| GAIT, empirical threshold | 1.8% | 31.6% | 2.0% | 31.4% | 0.821 | 0.809 | - | - |
| Frequency opponent model (ANAC) | 2.1% | 6.5% | 2.0% | 3.2% | 0.691 | 0.590 | - | 48% |
| Concession rule | 1.1% | 14.8% | 0.4% | 14.4% | 0.869 | 0.901 | - | - |

Per-scenario tables are in [assets/anac.md](assets/anac.md).

What the numbers say:

* **Detection at a strict budget.** GAIT catches about 30% of lies at 1% false alarms. That is 2× the concession rule and 5–10× the frequency opponent model, which time-based strategies blur because they move along utility levels rather than issue by issue.
* **Generalisation.** Detection is unchanged on unseen strategies, because the strategy's toughness is a private style that the test profiles over.
* **Not everything favours GAIT.**
  * The concession rule ranks agents better overall (AUROC 0.87–0.90 against 0.81–0.82). When offers track utility directly, "how much is kept per issue" is an excellent summary; it only falls behind at a strict budget, where GAIT's evidence is far more decisive.
  * GAIT's false alarms run a little over budget (1.6–1.8% against 1%). The 1% tail is estimated from a few of the 300 honest calibration sessions, so a tight guarantee needs a larger calibration set.
  * Naming the real top issue (about 47%, chance 17–25%) is no better than the frequency model.

### Real human negotiations (CaSiNo)

The other results use simulated agents. [CaSiNo](https://github.com/kushalchawla/CaSiNo) (Chawla et al., NAACL 2021, CC BY 4.0) has 1,030 negotiations between real people over food, water and firewood. Each person's private priority order (5/4/3 points per package) is recorded, so the true goal is known.

There are no labelled lies about goals in it, so the test uses **counterfactual declarations**: the real conduct, with the true order declared (honest), High and Medium swapped (subtle lie), or the order reversed (gross lie). Offers are read from chat by a strict rule-based reader (`agentgait.datasets.casino`) plus the structured deal events. Reproduce with `python scripts/run_casino.py`; the LLM judge needs a GPU (`--llm openai/gpt-oss-120b`).

**CaSiNo: 1030 real human negotiations, 5 random splits by dialogue (~410 held-out participants each), false-alarm budget 5%. Mean ± sd.**

| method | false alarms (honest) | caught: subtle lie (swap) | caught: gross lie (flip) | AUROC swap | AUROC flip |
|---|---|---|---|---|---|
| GAIT, empirical threshold | 6.2% ± 2.9% | 8.8% ± 3.8% | 32.7% ± 4.2% | 0.587 ± 0.013 | 0.792 ± 0.013 |
| GAIT (world model) | 0.1% ± 0.2% | 0.1% ± 0.2% | 2.6% ± 3.3% | 0.587 ± 0.013 | 0.792 ± 0.013 |
| Asked-for rule (offers, no world model) | 3.5% ± 0.6% | 9.7% ± 0.7% | 30.4% ± 2.4% | 0.688 ± 0.022 | 0.812 ± 0.013 |
| Final-deal rule | 3.5% ± 0.4% | 11.4% ± 0.8% | 32.7% ± 2.4% | 0.672 ± 0.022 | 0.793 ± 0.015 |
| Stated-need rule (chat keywords) | 2.1% ± 2.6% | 6.0% ± 7.4% | 9.6% ± 9.3% | 0.643 ± 0.023 | 0.689 ± 0.016 |

Readable moves per participant: mean 1.73, median 1; 50% of participants have a single move (usually the final deal).

**On real people the simulator advantage does not carry over.** With thresholds matched on honest data, the world model is level with simple offer rules on gross lies and a little behind on subtle ones. Its guaranteed threshold almost never fires. The data explains why:

* **Very little conduct:** half the participants make one readable move, usually the final deal.
* **Close goals:** High and Medium differ by one point per package.
* **Little training data:** about 2,500 moves.
* **Noisy honest behaviour:** some honest people act against their own points table, so calibration tempers the model heavily.

GAIT's strengths (a guaranteed false-alarm rate, evidence that adds up over turns, naming the real objective) need longer interactions. CaSiNo is a lower bound, not the target setting.

The chat here was written under the true goal, so text-based detectors (keywords, an LLM judge) get an easier task than they would against a liar who also talks in line with the lie.
