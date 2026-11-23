"""Built-in goal spaces for bundled checkpoints."""
from .schema import GoalSpace
from .sim.negotiation import GOAL_DIMS

NEGOTIATION = GoalSpace(
    names=GOAL_DIMS,
    simplex=(0, 1, 2, 3),
    nuisance=(4,),
    defaults=(0.25, 0.25, 0.25, 0.25, 0.5),
    labels={"price": "price", "duration": "contract duration",
            "lead_time": "delivery slack", "volume": "volume commitment",
            "firmness": "bargaining firmness"},
)

DOMAINS = {"negotiation-v1": NEGOTIATION}
