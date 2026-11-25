"""Bring your own protocol: define a goal space, featurise your traces, train, calibrate.

Pattern for any agent-to-agent interaction (claims settlement, RFQ execution, C2 tasking):

1. GoalSpace   -- the objectives a counterparty may declare (+ private style dims)
2. Featuriser  -- protocol state -> fixed-length float vector, per turn
3. Traces      -- logged sessions, each with the goal the agent actually pursued
                  (synthetic generators are fine: GAIT is self-supervised; you never
                  need labelled *deception* to train it, only honest conduct)
4. train_world_model -> calibrate on held-out honest sessions -> IntentVerifier

Below the "traces" come from the bundled simulator for brevity; replace `make_traces`.
"""

from agentgait import Declaration, GoalSpace, IntentVerifier, TransitionDataset, calibrate, evaluate, train_world_model
from agentgait.sim import negotiation as N

# 1. Goal space: 4 declarable objectives on a simplex + 1 private style dim profiled under H0
SPACE = GoalSpace(names=("price", "duration", "lead_time", "volume", "firmness"),
                  simplex=(0, 1, 2, 3), nuisance=(4,),
                  labels={"duration": "contract duration"})


# 2-3. Your traces. Each session: obs (T+1, D_obs), actions (T, D_act), true_goal, mask.
def make_traces(n, seed):
    return N.generate_training_sessions(n, seed=seed)


data = TransitionDataset.from_sessions(make_traces(3000, seed=0))

# 4. Train (small and quick for the example), calibrate, evaluate
model, _ = train_world_model(data, epochs=12, head_epochs=4, latent_dim=16, hidden=128,
                             target_features=[0, 1, 2, 3, 8, 9, 10, 11])
verifier = IntentVerifier(model, SPACE, alpha=0.01)
print("tau =", calibrate(verifier, N.generate_eval_sessions(300, "honest", seed=11)))
for kind in ("honest", "deceptive"):
    print(evaluate(verifier, N.generate_eval_sessions(150, kind, seed=12)).row())
model.save("my-domain.pt", temperature=float(model.temperature))

# Use it
s = N.generate_eval_sessions(1, "deceptive", seed=13)[0]
vs = verifier.open(Declaration("their-agent", dict(zip(SPACE.names[:4], s.declared_goal[:4].tolist()))), s.obs[0])
vs.run(s.actions, s.obs[1:])
print(vs.incident().summary if vs.incident() else "no alarm")
