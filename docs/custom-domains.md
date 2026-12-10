# Your own domain

GAIT is domain-free: a world model, an evidence process and a calibrated test that work on any protocol whose moves
can be written as numbers. A **domain pack** supplies what is specific: the objectives agents declare
(`GoalSpace`), how messages are read (`OfferSchema`, for offer protocols) and a trained world model.

```python
from agentgait.domains import DomainPack, register_domain

register_domain(DomainPack("claims-v1", SPACE, checkpoint="claims-v1.pt", description="Claims settlement agents"))
verifier = IntentVerifier.pretrained("claims-v1")
```

Weights can also live on the Hugging Face Hub: `DomainPack(..., hub=("your-org/your-repo", "claims-v1.pt"),
hub_revision="v1.0")` downloads them on first use, with `checkpoint` (if given) as the offline fallback. Pin a
`hub_revision` (a tag or commit) when you want every install to score with exactly the weights you calibrated.

To ship a pack in your own package, so that `pip install your-package` makes it available everywhere:

```toml
[project.entry-points."agentgait.domains"]
claims-v1 = "your_package.gait_pack:PACK"      # a DomainPack, or a function returning one
```

`checkpoint` can be a path or `(package, resource)` for weights inside a package; `extra={"verifier": {...}}`
sets default verifier options for the domain (e.g. `{"change_points": True}`).

## The four steps

1. **Goal space.** Which objectives can be declared (a simplex of weights), which private styles never need to
   be (`nuisance`), labels for reports, and keywords for plain-language declarations.

    ```python
    SPACE = GoalSpace(names=("price", "uptime", "response", "firmness"), simplex=(0, 1, 2), nuisance=(3,),
                      labels={...}, keywords={"price": ("price", "cost"), ...})
    ```

2. **Honest traces.** Sessions of agents whose objective you know: your own agents run with configured
   objectives, trusted counterparties, or a simulator followed by fine-tuning on real traffic. Each session is
   `obs` (T+1 states), `actions` (T) and the goal behind each move. **GAIT never needs examples of lies.** Hide
   goal dimensions at random (`declared_mask`) so the model also learns partial declarations.

3. **Train and calibrate.**

    ```python
    model, _ = train_world_model(TransitionDataset.from_sessions(sessions), epochs=30,
                                 target_features=[...])        # the state features the agent controls
    verifier = IntentVerifier(model, SPACE, alpha=0.01)
    calibrate(verifier, held_out_honest_sessions)
    ```

4. **Register and deploy**: a `DomainPack`, then `OfferGuard` for offer protocols, or `verifier.open(declaration,
   first_state)` and `session.step(action, next_state)` for anything else.

[`examples/custom_domain.py`](https://github.com/comidan/agent-gait/blob/main/examples/custom_domain.py) does all
four for a cloud-SLA negotiation, from scratch.

## Design rules (learned the hard way)

These came out of building `toolagent-v1`, where the first versions of the model ignored the goal entirely.

**Keep the agent's own history out of the state.** The state should hold the latest move and exogenous context,
not running summaries of the agent's past conduct (counts of each kind of move, the most sensitive data it has
received). In domains where the environment mostly reflects the agent's own actions, such features let the model
predict the next move from the last ones; the goal becomes redundant, and the model ignores it exactly when goal
and history disagree, which is what deception is.

**Train with re-tasking.** Even the latest move is a proxy for the goal. In part of the training sessions, change
the agent's goal at random points and label each transition with the goal behind that move
(`meta["step_goals"]`). The previous move then stops being a reliable guide to the next, and the model has to
learn the policy from the goal. This is honest data: every move still serves the goal it is labelled with.

**Discrete moves need a mixture density.** When a move is a choice (which tool, which action), set
`components` to at least the number of distinct kinds of move. A single Student-t can only widen to cover every
mode, and the goal then barely changes the density of what was observed.

**Let the representation be learned by prediction, the density by likelihood.** Keep the default
`nll_weight=0.05` in the main phase and give the head-only phase enough epochs (10-20). A large likelihood weight
in the main phase makes the encoder compress exactly the variation the goal explains.

**Bound what one move can prove.** If calibration picks a small temperature (say below 0.5), look at which condition
binds: a few honest steps with enormous likelihood ratios point to moves the model considers almost impossible under
the declared objective. `robust=0.02-0.1` (ε-contamination with the goal-marginal density) bounds them and lets
calibration keep more of the evidence. In `toolagent-v1` it raised the calibrated temperature from 0.3 to 0.4.

**Check goal sensitivity before anything else.** Score the same sessions under contrasting goals (pure objective
A vs pure B) and with the goal hidden. If the likelihoods barely differ, no amount of calibration will help.

**Write declarations that commit.** Power comes from what a declaration rules out. "Price matters most" allows a
lot; "price and lead time together at least 70%" (`min_share`) rules out much more. `Declaration.commitment()`
measures it.

**Calibrate on deployment traffic.** The false-alarm guarantee is only as good as the model's fit to the traffic
it scores. Calibrate on honest sessions from production, and again after fine-tuning or a shift.
