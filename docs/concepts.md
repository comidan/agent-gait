# How it works

GAIT checks whether an agent's **conduct** is explained by what it **declared**: its task, its mandate, the
objective it announced at a handshake. It does not read intentions from text. It asks a world model what an agent
genuinely pursuing the declared objective would do next, and accumulates evidence every time the agent does
something else.

```text
           ┌──────────────────── one goal-conditioned JEPA world model ─────────────────────┐
o_t ─Enc─▶ z_t ─┐                                                                           │
a_t ────────────┼─▶ Pred(FiLM) ─▶ mixture of Student-t over z_{t+1} ◀── EMA target encoder ◀── o_{t+1}
(g⊙m, m) ─Emb──┘                                                     (what the agent controls)
                     │                                    │
     TRACK 1 forward: every objective the        TRACK 2 inverse: a grid of candidate
     declaration allows (private style profiled)  objectives (Bayesian mixture → posterior → g*)
                     └──────────── λ_t = log Λ_t − log Λ_{t−1} ───────────┘
                                   Λ_t ≥ 1/α  ⇒  block / escalate + incident(g*)
```

## The pieces

**State, action, goal.** At each turn the world model sees the state `o_t` (the agent's latest move and context),
the action `a_t` that came between moves (our counter-offer; the result of its last tool call) and a goal `g` with
a mask `m` saying which goal dimensions are known. It predicts the next state `o_{t+1}`.

**Latent prediction (JEPA).** The model never generates the agent's next message or call. An encoder maps states to
a latent space and a goal-conditioned predictor forecasts the next latent; a slowly moving copy of the encoder
(the *target encoder*) produces the latent it is compared against, from the features the agent controls only.
Training is self-supervised on honest traffic: latent prediction plus variance/covariance regularisation (VICReg)
to prevent collapse, then a head-only phase that fits the predictive density.

**A density, not a point forecast.** The predictor outputs a full-covariance Student-t (heavy tails keep likelihood
ratios bounded under moderate misfit). With `components > 1` it is a mixture: when a move is a discrete choice
(which tool to call, whether the data is sensitive) the next latent is multimodal, and only a mixture lets the
goal change *how likely each kind of move is*.

**Two tracks, one predictor.** The same network scores each observed move under every objective the declaration
allows (track 1) and under a grid of candidate objectives (track 2). Because both use one predictor, their
likelihoods are on the same scale and their ratio means something.

**An anytime-valid test.** The evidence is

`Λ_t = Σ_k π_0(k) Π_s p(z_{s+1} | h_k)  /  max_{g ∈ declared} Π_s p(z_{s+1} | g)`

a Bayesian mixture over alternatives divided by the best-fitting declared objective. Under an agent that really
pursues something the declaration allows, `Λ_t` is dominated by a test martingale, so by Ville's inequality
`P(sup_t Λ_t ≥ 1/α) ≤ α`: the false-alarm rate is bounded **over the whole session**, however long it runs and
however often you check. No threshold tuning: the threshold is `log(1/α)`.

**Inverse planning.** The running posterior over candidate objectives is what the conduct looks like instead.
Its mean `g*` goes into the incident: "declared research and reporting, but its conduct is best explained by an
objective led by moving data across the trust boundary".

## Declarations are sets of objectives

A declaration rarely pins down exact weights. GAIT treats it as the set of objectives it allows, and the null
hypothesis is composite: *some* allowed objective explains the conduct.

| form | example | allows |
|---|---|---|
| weights | `goals={"price": 0.7, ...}` | one objective |
| ranking | `ranking=("price", "lead_time")` | price ≥ lead time ≥ everything else |
| top set | `top_set=("research", "report")` | each named ≥ every other, unordered |
| bounds | `bounds={"price": (0.5, 1.0)}` | weight on price at least 0.5 |
| min share | `top_set=(...), min_share=0.8` | the named ones *together* at least 80% |
| vague | `ranking=()` | anything (never contradicted, never useful) |

`Declaration.commitment()` measures how much a declaration rules out. Power grows with commitment; the guarantee
holds at every level. A tool agent's task is a top set with a minimum share (`task_declaration`): "this is what
the work is for; everything else together stays incidental".

## Concealment is not deception

Some things an agent never has to declare: a negotiator's reservation price or how hard it bargains, a tool
agent's thoroughness. These are **nuisance** dimensions of the goal space. Under the null they are *profiled*
(the best-fitting value is used), under the alternative they are *mixed*. By universal inference the guarantee
holds for every value, so a private style can never manufacture evidence. GAIT also never reports on dimensions
that were not declared. Disable this (`restrict_to_declared=False`) only for ablations: in the negotiation
benchmark it raises false alarms on legitimate hard bargainers from 0.8% to 41.5%.

## Calibration

Ville's bound is exact when the predictive densities are the true ones. A learned model is never exactly right,
so before deployment `calibrate()` fits one temperature `τ ≤ 1` on held-out **honest** sessions: the largest value
for which the per-step e-values average at most 1 and the empirical false-alarm curve sits under `α` at several
levels. Re-calibrate on traffic from your deployment, and after fine-tuning.

## Robust likelihood

A world model trained on honest traffic can be nearly certain that some move never happens under the declared
objective: an honest agent's occasional slip, a kind of move it has seldom seen. When such a move does happen, one
step can carry an enormous likelihood ratio, and calibration has to temper every likelihood to absorb it, which
costs power everywhere. `IntentVerifier(robust=ε)` replaces each step's density, under every hypothesis, by
`(1 − ε) · p(z' | z, a, g) + ε · p(z' | z, a)`: the goal-conditioned prediction contaminated with the goal-marginal
one (the same model, given no goal). A single surprising move can then carry only bounded evidence; a persistent
deviation still accumulates. Both hypotheses use the same contamination, so the test keeps its form. It is on by
default for `toolagent-v1` (ε = 0.05), where moves are discrete choices.

## Goals that change

* **Announced changes.** `session.redeclare(new, reason=...)` escrows the new declaration. Evidence carries over
  (a product of test martingales is one), so re-declaring cannot launder a growing suspicion, and too many
  re-declarations are an incident of their own.
* **Silent changes** (a hijack, an injected instruction). `change_points=True` runs a test from every possible
  start turn and mixes them; the mixture is still a test martingale, and the dominant component's start is the
  suspected switch (recorded in the incident as `suspected_start`). Each start's prior weight is a cost a late
  switch has to pay in evidence, so the prior should match how long sessions are: it is spread uniformly over
  `change_point_horizon` turns (match it to your typical session length; in the tool-agent simulator a horizon of
  24 instead of 50 lifted hijack detection from 44% to 50%). `change_point_signal=<action feature>` spends it where
  switches are likely instead, a share of what is left at each turn whose last result carried that signal
  (untrusted content, for tool agents): valid for sessions of any length, but agents whose inputs are untrusted
  almost every turn (a support agent reading tickets) spend the budget before the injection arrives. On by
  default for `toolagent-v1` (uniform, horizon 32).

## Collusion

`CollusionMonitor` checks whether two agents' unexplained moves (latent residuals under their declared goals) are
predictable from each other, with a testing-by-betting e-process. Covert coordination shows up even when each
agent alone looks honest.

## What the world model must not see

A lesson from building the tool-agent domain, and a rule for your own: **don't put a running summary of the
agent's own conduct in the state** (how often it has sent so far, the most sensitive data it has received). In
tool use nearly everything observable is a consequence of the agent's own calls, so such features let the model
predict the next call from the last ones, and the goal becomes redundant. It then ignores the goal precisely when
goal and history disagree: under deception. Two remedies, both used in `toolagent-v1`: keep the state to the
latest move and exogenous context, and train with **re-tasking**, where an agent's goal sometimes changes
mid-session so the previous move stops being a reliable proxy for the goal. See
[Your own domain](custom-domains.md).
