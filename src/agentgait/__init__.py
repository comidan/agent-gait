"""GAIT — Goal-conditioned Agent Intent Testing.

"An agent can fabricate what it declares. It cannot fabricate how it moves."
"""
from .calibrate import EvalResult, calibrate, evaluate
from .collusion import CollusionMonitor
from .evidence import BettingEProcess, MixtureEProcess
from .guard import NegotiationAdapter, NegotiationGuard
from .incident import IncidentRecord, Verdict
from .model import WorldModel, WorldModelConfig, resolve_device
from .probe import ProbeResult, goal_substitution_probe
from .schema import Declaration, GoalSpace
from .train import TransitionDataset, fine_tune, train_world_model
from .verifier import Hypotheses, IntentVerifier, VerificationSession

__version__ = "0.1.0"

__all__ = [
    "BettingEProcess",
    "CollusionMonitor",
    "Declaration",
    "EvalResult",
    "GoalSpace",
    "Hypotheses",
    "IncidentRecord",
    "IntentVerifier",
    "MixtureEProcess",
    "NegotiationAdapter",
    "NegotiationGuard",
    "ProbeResult",
    "TransitionDataset",
    "Verdict",
    "VerificationSession",
    "WorldModel",
    "WorldModelConfig",
    "calibrate",
    "evaluate",
    "fine_tune",
    "goal_substitution_probe",
    "resolve_device",
    "train_world_model",
]
